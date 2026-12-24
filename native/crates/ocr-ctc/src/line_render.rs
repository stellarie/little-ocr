//! Parallel whole-line synthetic VN renderer for segmentation-free CTC training.
//!
//! Renders full lines at height=32 using real fonts (`FontBank`) and real Steam VN backgrounds
//! (`BackgroundBank`), with realistic translucent dark/pastel panels, thick external outlines,
//! drop shadows, tight/touching kerning jitter, blur, low-res scaling, JPEG artifacts, and noise.

use ab_glyph::{point, Font, FontVec, PxScale, ScaleFont};
use image::imageops::FilterType;
use image::GrayImage;
use ocr_formats::Q8PackFile;
use ocr_render::image_ops::{
    gaussian_blur, jpeg_roundtrip, max_filter, min_filter, resize_area, resize_bilinear,
    sample_normal,
};
use ocr_render::{BackgroundBank, FontBank, GrayBackground};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn r4_pack_dialogue_coverage() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let pack_path = root.join("runs/v5_vk_r1/pack.q8pack");
        if !pack_path.is_file() || !root.join("data/fonts").is_dir() {
            return;
        }
        let pack = Q8PackFile::load(pack_path).unwrap();
        let fonts = FontBank::from_dir_limited(root.join("data/fonts"), 3, 100_000_000).unwrap();
        let mut r = LineRenderer::new(fonts, BackgroundBank::default(), &pack);
        assert_eq!(r.char_id('…'), Some(171));
        assert_eq!(r.char_id('—'), Some(10001));
        for ch in ['…', '—', '「', '」', '“', '”'] {
            let id = r.char_id(ch).unwrap();
            assert_eq!(pack.entries[id].ch, ch.to_string());
        }
        assert_eq!(r.char_id('３'), r.char_id('3'));
        let mut rng = SmallRng::seed_from_u64(42);
        let mut seen = HashSet::new();
        for _ in 0..10000 {
            let (ids, _) = r.sample_line_target(&mut rng, 24, 24, 0.0);
            assert_eq!(ids.len(), 24);
            seen.extend(ids);
        }
        let n = r
            .all_kanji_ids
            .iter()
            .filter(|id| seen.contains(*id))
            .count();
        println!("Han coverage {n}/{}", r.all_kanji_ids.len());
        assert!(n * 100 >= 95 * r.all_kanji_ids.len());
        let counts = [
            r.jp_sentences.len(),
            r.sc_sentences.len(),
            r.tc_sentences.len(),
        ];
        assert!(counts.iter().all(|&n| n >= 150));
        assert_eq!(
            r.add_corpus("jp\t駅で会おう\nsc\t这是哪里\ntc\t這是哪裡")
                .unwrap(),
            3
        );
        assert_eq!(
            counts.map(|n| n + 1),
            [
                r.jp_sentences.len(),
                r.sc_sentences.len(),
                r.tc_sentences.len()
            ]
        );
        assert!(r.add_corpus("   ").is_err());
        let a = r.validation_batch(10, 8, 16, true);
        let b = r.validation_batch(10, 8, 16, true);
        assert_eq!(a.input, b.input);
        assert_eq!(a.targets, b.targets);
        assert!(a.texts.iter().any(|t| t.contains("……") && t.contains("——")));
    }
}

#[derive(Debug, Clone)]
pub struct LineBatch {
    /// Row-major NCHW `[batch, 1, 32, width]`, normalized to `[-1, 1]`.
    pub input: Vec<f32>,
    pub batch_size: usize,
    /// Padded batch width (multiple of 4).
    pub width: usize,
    /// Active frame counts per sample (`<= width / 4`).
    pub valid_t: Vec<usize>,
    /// Target prototype IDs per sample.
    pub targets: Vec<Vec<usize>>,
    /// Center frame index (`t = cx / 4`) per rendered char for optional training-only CTC warm-start.
    pub char_frames: Vec<Vec<usize>>,
    /// Ground-truth Unicode strings per sample.
    pub texts: Vec<String>,
}

/// Curated character frequency pools for realistic JP/SC/TC dialogue & article sampling (never copied from test lines).
const JP_HIRA: &str = "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをんっゃゅょぁぃぅぇぉがぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽ";
const JP_KATA: &str = "アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワヲンッャュョァィゥェォガギグゲゴザジズゼゾダヂヅデドバビブベボパピプペポー";
const JP_PUNCT: &str = "「」『』、。！？…ー〜・（）：；";
const ZH_SC_COMMON: &str = "的一是不了人我在有他这为之大来以个中上们到说国和地也子时道出而要于就下得可你年生自会那后能对着事其里所去行过家十用发天如然作方成者多日都三小军二无同么经法当起与好看学进种将还分此心前面又定见只主没公从把给却很还如果因为所以但是虽然而且或者还是已经正在可以应该必须需要知道觉得喜欢希望认为相信明白发现告诉回答问话声音眼神笑容心里感觉世界时间地方今天明天昨天现在以后以前东西事情工作生活学习朋友同学老师父母家人孩子男人女人少女少年自己别人大家什么怎么为什么多少哪里哪个谁吗呢吧啊呀哦嗯唉哈嘿哇嘻哼";
const ZH_TC_COMMON: &str = "的一是不了人我在有他這為之大來以個中上們到說國和地也子時道出而要於就下得可你年生自會那後能對著事其裡所去行過家十用發天如然作方成者多日都三小軍二無同麼經法當起與好看學進種將還分此心前面又定見只主沒公從把給卻很如果因為所以但是雖然而且或者還是已經正在可以應該必須需要知道覺得喜歡希望認為相信明白發現告訴回答問話聲音眼神笑容心裡感覺世界時間地方今天明天昨天現在以後以前東西事情工作生活學習朋友同學老師父母家人孩子男人女人少女少年自己別人大家什麼怎麼為什麼多少哪裡哪個誰嗎呢吧啊呀哦嗯唉哈嘿哇嘻哼";
const ZH_PUNCT: &str = "「」『』“”‘’，。！？…—；：（）《》・";
const ASCII_NUM: &str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!?.,-/:()%+";

/// Leak-free natural Japanese dialogue & article sentences for realistic CTC language patterns.
const JP_SENTENCES: &[&str] = &[
    "「おはよう、今日もいい天気だね。」",
    "「ちょっと待って！まだ準備ができてないよ！」",
    "「そんなこと、最初から分かってたはずなのに……」",
    "「ねえ、放課後に駅前の喫茶店で話さない？」",
    "「大丈夫、きっとうまくいくから心配しないで。」",
    "「えっ、本当なの？嘘じゃないよね？」",
    "「もう遅いから、今日はここで解散しよう。」",
    "「ありがとう。君がいてくれて本当に助かったよ。」",
    "「ふふっ、そんなに慌てなくても逃げないってば。」",
    "「信じられない……こんな偶然があるなんて。」",
    "「約束したじゃないか、絶対に諦めないって！」",
    "「窓の外を見ると、静かに雪が降り始めていた。」",
    "「あの日の記憶は、今でも鮮明に心に残っている。」",
    "「風が少し冷たくなってきたね。そろそろ帰ろうか。」",
    "「図書室の隅で、彼女は古びた本をじっと読んでいた。」",
    "「理由は分からないけれど、なぜか懐かしい気がした。」",
    "「次の電車まであと五分しかない！急ごう！」",
    "「ごめんね、昨日は連絡できなくて悪かったよ。」",
    "「もし時間を戻せるなら、もう一度やり直したい。」",
    "「夕焼けに染まった校舎の廊下を二人で歩いた。」",
    "「この街の景色は、十年前とほとんど変わっていない。」",
    "「何か隠していることがあるなら、正直に話してほしい。」",
    "「コーヒーを一口飲んで、大きくため息をついた。」",
    "「新しい季節の始まりに、少しだけ胸が高鳴る。」",
    "「計画は予定通り進んでいる。あとは本番を待つだけだ。」",
    "「夜空に広がる星を見上げながら、静かに願いを込めた。」",
    "「そんな冗談を言ってる場合じゃないでしょ！」",
    "「分かった、君の意見を信じて任せることにするよ。」",
    "「雨音が窓ガラスを叩く音が、部屋の中に響いていた。」",
    "「大切なのは結果だけじゃない、そこまでの過程だよ。」",
    "『システムを起動します。しばらくお待ちください。』",
    "『セーブデータを読み込みました。続きから再開します。』",
    "「おい、その書類はもう確認が終わったのか？」",
    "「はい、先ほど部長の机の上に置いておきました。」",
    "「最近、仕事が忙しくてなかなか休みが取れないんだ。」",
    "「たまには息抜きも必要だよ。週末に温泉でも行こう。」",
    "「この小説の結末、予想外すぎて驚いちゃった！」",
    "「料理の腕が上がったね、すごく美味しいよ。」",
    "「猫が日向でのんびり昼寝をしている姿に癒やされる。」",
    "「遠くから祭りの太鼓と笛の音が聞こえてきた。」",
];

/// Leak-free natural Simplified Chinese dialogue & article sentences.
const SC_SENTENCES: &[&str] = &[
    "「早上好，今天的天气真不错啊。」",
    "「等一下！我还没有准备好呢！」",
    "「这种事情，从一开始你就应该知道的吧……」",
    "「放学后我们去车站旁边的咖啡馆聊聊吧？」",
    "「放心吧，一切都会顺利解决的，别太担心。」",
    "「真的吗？你没有在开玩笑吧？」",
    "「时间不早了，今天就先到这里吧。」",
    "「谢谢你，有你在身边真的帮了大忙。」",
    "「窗外不知什么时候开始下起了细雨。」",
    "「那天的记忆直到现在依然清晰地留在脑海里。」",
    "「风有点凉了，我们还是早点回去吧。」",
    "「图书馆的角落里，她正安静地翻阅着一本旧书。」",
    "「距离下一班列车只剩五分钟了，快跑！」",
    "「抱歉，昨天太忙了忘记给你回消息。」",
    "「如果时间能够倒流，我一定会做出不同的选择。」",
    "「夕阳把教学楼的走廊染成了一片温暖的橘红色。」",
    "「这座城市的风景和十年前几乎没有什么变化。」",
    "「如果你有什么隐瞒的事情，请直接告诉我。」",
    "「计划正在按部就班地推进，剩下的就是等待结果了。」",
    "「最重要的不只是结果，还有我们一起努力的过程。」",
    "“系统正在初始化，请稍候片刻。”",
    "“这份报告的数据已经全部核对完毕，没有发现异常。”",
    "“最近工作压力有点大，周末一起出去散散心吧。”",
    "“这本小说的结局完全出乎意料，写得太精彩了！”",
];

/// Leak-free natural Traditional Chinese dialogue & article sentences.
const TC_SENTENCES: &[&str] = &[
    "「早安，今天的天氣真是不錯呢。」",
    "「等一下！我還沒有準備好啊！」",
    "「這種事情，從一開始你就應該明白的吧……」",
    "「放學後我們去車站附近的咖啡廳聊聊好嗎？」",
    "「別擔心，一切都會順利解決的。」",
    "「真的嗎？你不是在開玩笑吧？」",
    "「時間已經很晚了，今天就先解散吧。」",
    "「謝謝你，幸好有你在才幫了這麼大的忙。」",
    "「窗外不知何時開始下起了細雨，空氣變得微涼。」",
    "「那天的記憶至今依然清晰地留在心底。」",
    "「圖書館的角落裡，她正專注地讀著一本舊書。」",
    "「距離下一班列車只剩五分鐘了，快點走吧！」",
    "「這座城市的風景與十年前幾乎沒有什麼改變。」",
    "『系統啟動完成，正在載入儲存資料。』",
];

pub struct LineRenderer {
    fonts: FontBank,
    backgrounds: BackgroundBank,
    id_to_char: Vec<char>,
    char_to_id: HashMap<char, usize>,
    digits: Vec<usize>,
    rare_han: Vec<usize>,
    jp_hira: Vec<usize>,
    jp_kata: Vec<usize>,
    jp_punct: Vec<usize>,
    zh_sc_common: Vec<usize>,
    zh_tc_common: Vec<usize>,
    zh_punct: Vec<usize>,
    ascii_ids: Vec<usize>,
    all_kanji_ids: Vec<usize>,
    /// Script-partitioned pools from `pack.q8pack` (`modern_ja`, `modern_zh_sc`, `modern_zh_tc`).
    jp_kanji_ids: Vec<usize>,
    sc_hanzi_ids: Vec<usize>,
    tc_hanzi_ids: Vec<usize>,
    /// Font index pools grouped by script coverage so SC/TC/JP lines render in authentic fonts.
    jp_fonts: Vec<usize>,
    sc_fonts: Vec<usize>,
    tc_fonts: Vec<usize>,
    /// Pre-mapped leak-free natural dialogue & article sentence pools.
    jp_sentences: Vec<Vec<usize>>,
    sc_sentences: Vec<Vec<usize>>,
    tc_sentences: Vec<Vec<usize>>,
}

fn sample_dialogue(pool: &[Vec<usize>], min: usize, max: usize, rng: &mut SmallRng) -> Vec<usize> {
    let mut ids = Vec::with_capacity(max);
    while ids.len() < min {
        let line = &pool[rng.gen_range(0..pool.len())];
        let n = line.len().min(max - ids.len());
        let start = if ids.is_empty() {
            rng.gen_range(0..=line.len() - n)
        } else {
            0
        };
        ids.extend_from_slice(&line[start..start + n]);
    }
    ids
}

impl LineRenderer {
    pub fn new(fonts: FontBank, backgrounds: BackgroundBank, pack: &Q8PackFile) -> Self {
        let mut char_to_id = HashMap::with_capacity(pack.entries.len());
        let mut id_to_char = Vec::with_capacity(pack.entries.len());
        let mut all_kanji_ids = Vec::new();
        let mut jp_kanji_ids = Vec::new();
        let mut sc_hanzi_ids = Vec::new();
        let mut tc_hanzi_ids = Vec::new();
        for e in &pack.entries {
            if let Some(ch) = e.ch.chars().next() {
                let id = e.prototype_id;
                char_to_id.insert(ch, id);
                if id >= id_to_char.len() {
                    id_to_char.resize(id + 1, ' ');
                }
                id_to_char[id] = ch;
                let cp = ch as u32;
                if (0x4E00..=0x9FFF).contains(&cp) {
                    all_kanji_ids.push(id);
                    if e.script_id == "modern_ja" || e.script_id == "jp_core" {
                        jp_kanji_ids.push(id);
                    } else if e.script_id == "modern_zh_sc" {
                        sc_hanzi_ids.push(id);
                    } else if e.script_id == "modern_zh_tc" {
                        tc_hanzi_ids.push(id);
                    }
                }
            }
        }
        if jp_kanji_ids.is_empty() {
            jp_kanji_ids = all_kanji_ids.clone();
        }
        if sc_hanzi_ids.is_empty() {
            sc_hanzi_ids = all_kanji_ids.clone();
        }
        if tc_hanzi_ids.is_empty() {
            tc_hanzi_ids = all_kanji_ids.clone();
        }
        let map_str = |s: &str| -> Vec<usize> {
            s.chars()
                .filter_map(|c| char_to_id.get(&c).copied())
                .collect()
        };

        // Classify loaded fonts by script glyph coverage for authentic JP/SC/TC rendering.
        let jp_probe: Vec<char> = "あいうえおカキク漢字話".chars().collect();
        let sc_probe: Vec<char> = "这说国为时们对发经进还见没".chars().collect();
        let tc_probe: Vec<char> = "這說國為時們對發經進還見沒體繁".chars().collect();
        let mut jp_fonts = Vec::new();
        let mut sc_fonts = Vec::new();
        let mut tc_fonts = Vec::new();
        for fi in 0..fonts.len() {
            let f = fonts.get(fi);
            if jp_probe.iter().all(|&c| f.glyph_id(c).0 != 0) {
                jp_fonts.push(fi);
            }
            if sc_probe.iter().all(|&c| f.glyph_id(c).0 != 0) {
                sc_fonts.push(fi);
            }
            if tc_probe.iter().all(|&c| f.glyph_id(c).0 != 0) {
                tc_fonts.push(fi);
            }
        }

        let dialogue = |list: &[&str], places: &str, replies: &str| {
            let mut lines: Vec<_> = list.iter().map(|s| map_str(s)).collect();
            for place in places.split_whitespace() {
                for reply in replies.split_whitespace() {
                    lines.push(map_str(&format!("「{place}{reply}」")));
                }
            }
            lines.retain(|ids| ids.len() >= 3);
            lines
        };
        let jp_sentences = dialogue(
            JP_SENTENCES,
            "港の倉庫で 霧の深い峠で 廃線の踏切で 市役所の受付で 旅館の玄関で 地下鉄の改札で
             病院の待合室で 神社の境内で 営業所の駐車場で 城跡の展望台で 水族館の裏口で
             商店街の薬局で 美術館の中庭で 劇場の楽屋で 避難所の体育館で 雪山の宿で",
            "青い封筒を拾ったんだ。 偶然、幼なじみに出会ったの。 財布を落としたらしい。
             誰かが僕の名前を呼んだ。 妙な噂を耳にしたよ。 怪しい影を見かけなかった？
             合流する予定だったのに…… 兄が迎えに来るのを待ってる。 無線機の電池が切れた！
             証拠の写真を撮ったぞ。 迷子の姉妹を保護しました。 手袋を片方なくしちゃった。
             謎の暗号を解いたんだ！ 懐中時計を交換したよね？ 警備員に事情を説明して。
             鍵の束を預かったんだけど……",
        );
        let sc_sentences = dialogue(
            SC_SENTENCES,
            "趁着天还没黑， 等暴风雨停了， 如果航班取消， 等修理厂开门， 要是隧道封了，
             既然预算有限， 等博物馆闭馆， 趁队长还在， 等邻居搬走以后， 等这场比赛结束，
             要是计划有变， 等潮水退了， 趁巡逻队还没回来， 等医生检查完， 等电梯修好，
             如果明天放假，",
            "咱们去码头碰头吧。 你能陪我去趟银行吗？ 先把合同送到律师那里。
             我就去仓库取工具。 别忘了通知旅客换票。 我打算骑车绕过那座桥。
             你负责清点剩下的物资。 我们再商量撤退路线。 请把钥匙交给值班经理。
             我得回宿舍拿护照。 把录音备份到电脑上吧。 记得提前预约会议室。
             谁去照顾受伤的小狗？ 我想亲自向她道歉…… 先确认一下设备是否正常。
             帮我把这箱药品搬上车！",
        );
        let tc_sentences = dialogue(
            TC_SENTENCES,
            "剛才在櫃檯， 昨晚在巷口， 那年在漁村， 前天在診所， 週末在書店， 上次在郵局，
             昨天在餐廳， 剛剛在車站， 那天在碼頭， 清晨在市場， 中午在校門口， 傍晚在廣場，
             早上在辦公室， 上個月在劇院， 放學後在操場， 上星期在機場，",
            "我碰巧遇見了舅舅。 有人把雨傘拿錯了。 我差點忘了領包裹！
             是誰偷偷換掉了照片？ 我看到一隻受傷的麻雀。 媽媽突然接到一通電話。
             我才發現鑰匙不見了…… 他終於承認自己的錯誤。 他們為了獎金吵了一架。
             有個陌生人問我怎麼去醫院。 你為什麼突然跑掉？ 他答應陪我去買禮物。
             她把戒指還給了我。 我無意間聽見了那段對話。 警察攔住了那輛貨車。
             姊姊送了我一張音樂會的票。",
        );
        let mut in_dialogue = vec![false; id_to_char.len()];
        for &id in jp_sentences
            .iter()
            .chain(&sc_sentences)
            .chain(&tc_sentences)
            .flatten()
        {
            in_dialogue[id] = true;
        }
        let rare_han = all_kanji_ids
            .iter()
            .copied()
            .filter(|&id| !in_dialogue[id])
            .collect();

        Self {
            fonts,
            backgrounds,
            id_to_char,
            jp_hira: map_str(JP_HIRA),
            jp_kata: map_str(JP_KATA),
            jp_punct: map_str(JP_PUNCT),
            zh_sc_common: map_str(ZH_SC_COMMON),
            zh_tc_common: map_str(ZH_TC_COMMON),
            zh_punct: map_str(ZH_PUNCT),
            ascii_ids: map_str(ASCII_NUM),
            all_kanji_ids,
            jp_kanji_ids,
            sc_hanzi_ids,
            tc_hanzi_ids,
            jp_fonts,
            sc_fonts,
            tc_fonts,
            jp_sentences,
            sc_sentences,
            tc_sentences,
            rare_han,
            digits: map_str("０１２３４５６７８９0123456789"),
            char_to_id,
        }
    }

    fn char_id(&self, ch: char) -> Option<usize> {
        self.char_to_id.get(&ch).copied().or_else(|| {
            if ('０'..='９').contains(&ch) {
                self.char_to_id
                    .get(&char::from_u32(ch as u32 - 0xfee0)?)
                    .copied()
            } else {
                None
            }
        })
    }

    /// UTF-8, optional jp/sc/tc tab.
    pub fn add_corpus(&mut self, text: &str) -> Result<usize, String> {
        let mut added = 0;
        for line in text.lines() {
            let (tag, text) = line
                .trim_start_matches('\u{feff}')
                .split_once('\t')
                .unwrap_or(("", line));
            let ids: Vec<_> = text.chars().filter_map(|c| self.char_id(c)).collect();
            if ids.len() < 3 {
                continue;
            }
            let pool = match tag {
                "jp" | "ja" => &mut self.jp_sentences,
                "tc" => &mut self.tc_sentences,
                "sc" => &mut self.sc_sentences,
                "" if text.chars().any(|c| ('ぁ'..='ヿ').contains(&c)) => &mut self.jp_sentences,
                "" if text
                    .chars()
                    .any(|c| "這個們為說會裡對學還見體實時來".contains(c)) =>
                {
                    &mut self.tc_sentences
                }
                "" => &mut self.sc_sentences,
                _ => return Err(format!("unknown corpus script: {tag}")),
            };
            pool.push(ids);
            added += 1;
        }
        if added == 0 {
            return Err("no usable corpus lines".into());
        }
        Ok(added)
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_char.len()
    }

    pub fn font_count(&self) -> usize {
        self.fonts.len()
    }

    pub fn bg_count(&self) -> usize {
        self.backgrounds.len()
    }

    fn pick_from(&self, pool: &[usize], rng: &mut SmallRng) -> usize {
        if pool.is_empty() {
            rng.gen_range(0..self.id_to_char.len())
        } else {
            pool[rng.gen_range(0..pool.len())]
        }
    }

    /// Script pool hint returned alongside sampled target IDs for authentic font selection.
    fn pick_script_fonts(&self, script: u8) -> &[usize] {
        match script {
            1 if !self.jp_fonts.is_empty() => &self.jp_fonts,
            2 if !self.sc_fonts.is_empty() => &self.sc_fonts,
            3 if !self.tc_fonts.is_empty() => &self.tc_fonts,
            _ => &[],
        }
    }

    pub fn jp_font_count(&self) -> usize {
        self.jp_fonts.len()
    }

    pub fn sc_font_count(&self) -> usize {
        self.sc_fonts.len()
    }

    pub fn tc_font_count(&self) -> usize {
        self.tc_fonts.len()
    }

    fn sample_line_target(
        &self,
        rng: &mut SmallRng,
        min_len: usize,
        max_len: usize,
        uniform_prob: f32,
    ) -> (Vec<usize>, u8) {
        let len = rng.gen_range(min_len..=max_len.max(min_len)).max(1);
        if rng.gen::<f32>() < uniform_prob {
            return (
                (0..len)
                    .map(|_| rng.gen_range(0..self.vocab_size()))
                    .collect(),
                0,
            );
        }
        let script = match rng.gen_range(0..10) {
            0..=4 => 1,
            5..=7 => 2,
            _ => 3,
        };
        let (sentences, common, han, punct) = match script {
            1 => (
                &self.jp_sentences,
                &self.jp_hira,
                &self.jp_kanji_ids,
                &self.jp_punct,
            ),
            2 => (
                &self.sc_sentences,
                &self.zh_sc_common,
                &self.sc_hanzi_ids,
                &self.zh_punct,
            ),
            _ => (
                &self.tc_sentences,
                &self.zh_tc_common,
                &self.tc_hanzi_ids,
                &self.zh_punct,
            ),
        };
        if !sentences.is_empty() && rng.gen_bool(0.5) {
            return (sample_dialogue(sentences, min_len.max(1), len, rng), script);
        }
        let mut ids = Vec::with_capacity(len);
        let quotes = match rng.gen_range(0..10) {
            0..=2 => Some(('「', '」')),
            3..=4 if script == 2 => Some(('“', '”')),
            3..=4 => Some(('『', '』')),
            _ => None,
        }
        .filter(|_| len >= 4)
        .and_then(|(l, r)| self.char_id(l).zip(self.char_id(r)));
        if let Some((open, _)) = quotes {
            ids.push(open);
        }
        let end = len - usize::from(quotes.is_some());
        while ids.len() < end {
            let roll = rng.gen_range(0..100);
            if roll < 5 && ids.len() + 2 <= end {
                if let Some(id) = self.char_id(if roll < 3 { '…' } else { '—' }) {
                    ids.extend([id, id]);
                    continue;
                }
            }
            let pool = match roll {
                5..=34 => &self.all_kanji_ids,
                35..=49 => han,
                50..=59 if script == 1 => &self.jp_kata,
                60..=67 => punct,
                68..=71 => &self.digits,
                72..=74 => &self.ascii_ids,
                _ => common,
            };
            ids.push(self.pick_from(pool, rng));
        }
        if let Some((_, close)) = quotes {
            ids.push(close);
        }
        (ids, script)
    }

    fn pick_line_font<'a>(&'a self, chars: &[char], script: u8, rng: &mut SmallRng) -> &'a FontVec {
        let pool = self.pick_script_fonts(script);
        if !pool.is_empty() {
            // Try up to 8 fonts from the script-authentic pool so coverage is ~100% and style is diverse.
            let start = rng.gen_range(0..pool.len());
            let mut best_font = self.fonts.get(pool[start]);
            let mut best_cov = 0usize;
            for step in 0..8.min(pool.len()) {
                let fi = pool[(start + step) % pool.len()];
                let f = self.fonts.get(fi);
                let cov = chars.iter().filter(|&&c| f.glyph_id(c).0 != 0).count();
                if cov > best_cov {
                    best_cov = cov;
                    best_font = f;
                    if cov == chars.len() {
                        break;
                    }
                }
            }
            return best_font;
        }
        let n = self.fonts.len();
        let start = rng.gen_range(0..n);
        let mut best_font = self.fonts.get(start);
        let mut best_cov = 0usize;
        for step in 0..12.min(n) {
            let f = self.fonts.get((start + step * 7) % n);
            let cov = chars.iter().filter(|&&c| f.glyph_id(c).0 != 0).count();
            if cov > best_cov {
                best_cov = cov;
                best_font = f;
                if cov == chars.len() {
                    break;
                }
            }
        }
        best_font
    }

    /// Render ONE line into a grayscale image `[32, w]` (0..=255) and return `(pixels, width, char_frames)`.
    pub fn render_single_line(&self, target: &[usize], seed: u64, vn_heavy: bool) -> (Vec<u8>, usize, Vec<usize>) {
        self.render_single_line_script(target, seed, vn_heavy, 0)
    }

    /// Render ONE line using a script-authentic font pool (`0=any, 1=JP, 2=SC, 3=TC`).
    pub fn render_single_line_script(
        &self,
        target: &[usize],
        seed: u64,
        vn_heavy: bool,
        script: u8,
    ) -> (Vec<u8>, usize, Vec<usize>) {
        let mut rng = SmallRng::seed_from_u64(seed);
        let chars: Vec<char> = target
            .iter()
            .map(|&id| {
                let ch = self.id_to_char[id];
                if ch.is_ascii_digit() && rng.gen_bool(0.5) {
                    let wide = char::from_u32(ch as u32 + 0xfee0).unwrap();
                    if self.char_id(wide) == Some(id)
                        && (0..self.fonts.len()).any(|i| self.fonts.get(i).glyph_id(wide).0 != 0)
                    {
                        return wide;
                    }
                }
                ch
            })
            .collect();
        let base_font = self.pick_line_font(&chars, script, &mut rng);

        // Render at 2x supersampling (height = 64 -> downsample to 32) for crisp VN outlines.
        let ss = 2usize;
        let out_h = 32usize;
        let canvas_h = out_h * ss;
        // Detector crop jitter / loose vertical margins (30% loose crop mode).
        let loose_crop = rng.gen::<f32>() < 0.30;
        let max_px_for_len = if chars.len() > 26 { 24.0f32 } else { 26.5f32 };
        let font_px = if loose_crop {
            rng.gen_range(12.5f32..=20.0f32.min(max_px_for_len)) * ss as f32
        } else {
            rng.gen_range(16.5f32..=max_px_for_len) * ss as f32
        };
        let scale = PxScale::from(font_px);

        // Compute horizontal layout with realistic tracking & asymmetric detector crop jitter.
        let tracking_px = rng.gen_range(-1.8f32..=3.2f32) * ss as f32;
        let pad_left = if loose_crop {
            rng.gen_range(2.0f32..=18.0f32) * ss as f32
        } else {
            rng.gen_range(4.0f32..=12.0f32) * ss as f32
        };
        let pad_right = if loose_crop {
            rng.gen_range(2.0f32..=18.0f32) * ss as f32
        } else {
            rng.gen_range(4.0f32..=12.0f32) * ss as f32
        };
        let base_y_off = if loose_crop {
            rng.gen_range(-4.5f32..=4.5f32) * ss as f32
        } else {
            rng.gen_range(-2.5f32..=2.5f32) * ss as f32
        };

        let mut glyph_infos: Vec<(&FontVec, ab_glyph::GlyphId, f32, f32)> = Vec::with_capacity(chars.len());
        let mut char_cx_px: Vec<f32> = Vec::with_capacity(chars.len());
        let mut cur_x = pad_left;
        let baseline_y = (canvas_h as f32) * 0.78 + base_y_off;

        for &ch in &chars {
            let font = if base_font.glyph_id(ch).0 != 0 {
                base_font
            } else {
                self.fonts.pick_for_char_checked(ch, &mut rng).unwrap_or(base_font)
            };
            let gid = font.glyph_id(ch);
            let sf = font.as_scaled(scale);
            let adv = sf.h_advance(gid).max(font_px * 0.30);
            let char_y_jit = rng.gen_range(-0.6f32..=0.6f32) * ss as f32;
            glyph_infos.push((font, gid, cur_x, baseline_y + char_y_jit));
            char_cx_px.push((cur_x + adv * 0.5) / ss as f32);
            // Keep tight minimum advance so CTC always gets enough width frames per char!
            cur_x += (adv + tracking_px).max(font_px * 0.55);
        }

        let canvas_w = ((cur_x + pad_right).ceil() as usize).max(32 * ss);
        let out_w = (canvas_w / ss).max(32).min(1536);
        let canvas_w = out_w * ss;
        let max_frame = (out_w.div_ceil(4)).saturating_sub(1);
        let char_frames: Vec<usize> = char_cx_px
            .into_iter()
            .map(|cx| ((cx / 4.0).floor().max(0.0) as usize).min(max_frame))
            .collect();

        // Rasterize glyph alpha mask [canvas_h, canvas_w] in 0..=255.
        let mut mask = vec![0.0f32; canvas_w * canvas_h];
        for (font, gid, gx, gy) in glyph_infos {
            let glyph = gid.with_scale_and_position(scale, point(gx, gy));
            if let Some(outlined) = font.outline_glyph(glyph) {
                let bounds = outlined.px_bounds();
                outlined.draw(|rx, ry, cov| {
                    let px = bounds.min.x as isize + rx as isize;
                    let py = bounds.min.y as isize + ry as isize;
                    if px >= 0 && px < canvas_w as isize && py >= 0 && py < canvas_h as isize {
                        let idx = py as usize * canvas_w + px as usize;
                        let v = (cov * 255.0).clamp(0.0, 255.0);
                        if v > mask[idx] {
                            mask[idx] = v;
                        }
                    }
                });
            }
        }

        // Sample rendering profile.
        let r_prof: f32 = rng.gen();
        let composite_p = if vn_heavy { 0.65 } else { 0.40 };

        let mut comp = if r_prof < 0.16 {
            // Clean dark ink on light ground
            let bg = rng.gen_range(228.0f32..=255.0f32);
            let fg = rng.gen_range(0.0f32..=45.0f32);
            mask.iter()
                .map(|&a| {
                    let ga = a / 255.0;
                    bg * (1.0 - ga) + fg * ga
                })
                .collect::<Vec<f32>>()
        } else if r_prof < 0.28 {
            // Clean light ink on dark ground
            let bg = rng.gen_range(0.0f32..=40.0f32);
            let fg = rng.gen_range(220.0f32..=255.0f32);
            mask.iter()
                .map(|&a| {
                    let ga = a / 255.0;
                    bg * (1.0 - ga) + fg * ga
                })
                .collect::<Vec<f32>>()
        } else if r_prof < 1.0 - composite_p {
            // Mild morph + gradient + slight noise
            let dark_on_light = rng.gen::<bool>();
            let m = match rng.gen_range(0..3) {
                0 => min_filter(&mask, canvas_w, canvas_h, 1),
                1 => max_filter(&mask, canvas_w, canvas_h, 1),
                _ => mask.clone(),
            };
            let bg0 = if dark_on_light { rng.gen_range(200.0..=255.0) } else { rng.gen_range(10.0..=70.0) };
            let fg = if dark_on_light { rng.gen_range(0.0..=60.0) } else { rng.gen_range(205.0..=255.0) };
            let grad = rng.gen_range(-18.0f32..=18.0f32);
            let mut buf = vec![0.0f32; canvas_w * canvas_h];
            for y in 0..canvas_h {
                let bgy = (bg0 + grad * (y as f32 / canvas_h as f32)).clamp(0.0, 255.0);
                for x in 0..canvas_w {
                    let idx = y * canvas_w + x;
                    let ga = m[idx] / 255.0;
                    buf[idx] = bgy * (1.0 - ga) + fg * ga;
                }
            }
            buf
        } else {
            // Realistic VN dialogue panel composite (background crop + translucent panel + shadow + outline + fill)
            let bgs: &[Arc<GrayBackground>] = self.backgrounds.as_slice();
            let mut bg = if !bgs.is_empty() {
                let patch = &bgs[rng.gen_range(0..bgs.len())];
                let mut out_bg = vec![0.0f32; canvas_w * canvas_h];
                let max_x0 = patch.width.saturating_sub(out_w);
                let max_y0 = patch.height.saturating_sub(out_h);
                let x0 = if max_x0 > 0 { rng.gen_range(0..=max_x0) } else { 0 };
                let y0 = if max_y0 > 0 { rng.gen_range(0..=max_y0) } else { 0 };
                for y in 0..canvas_h {
                    let sy = (y0 + (y / ss)).min(patch.height - 1);
                    let row = y * canvas_w;
                    for x in 0..canvas_w {
                        // Mirror-wrap horizontally so wide lines (<=1024px) never show hard 128px tile seams.
                        let tx = x0 + (x / ss);
                        let period = (patch.width * 2).max(2);
                        let tm = tx % period;
                        let sx = if tm < patch.width {
                            tm
                        } else {
                            period - 1 - tm
                        };
                        out_bg[row + x] = patch.pixels[sy * patch.width + sx] as f32;
                    }
                }
                out_bg
            } else {
                vec![rng.gen_range(40.0f32..=180.0f32); canvas_w * canvas_h]
            };

            let pastel_panel = rng.gen::<f32>() < 0.28;
            if pastel_panel {
                let panel_lum = rng.gen_range(205.0f32..=248.0f32);
                let panel_alpha = rng.gen_range(0.40f32..=0.92f32);
                for v in &mut bg {
                    *v = *v * (1.0 - panel_alpha) + panel_lum * panel_alpha;
                }
            } else {
                let panel_lum = rng.gen_range(5.0f32..=55.0f32);
                let panel_alpha = rng.gen_range(0.20f32..=0.88f32);
                for v in &mut bg {
                    *v = *v * (1.0 - panel_alpha) + panel_lum * panel_alpha;
                }
            }

            // Drop shadow (hard or soft-blurred)
            if rng.gen::<f32>() < 0.72 {
                let dx = rng.gen_range(1isize..=3) * ss as isize;
                let dy = rng.gen_range(1isize..=3) * ss as isize;
                let shadow_alpha = rng.gen_range(0.40f32..=0.85f32);
                let shadow_lum = if pastel_panel { rng.gen_range(140.0..=210.0) } else { 0.0 };
                let soft_shadow = rng.gen::<f32>() < 0.45;
                let shadow_mask = if soft_shadow {
                    let sig = rng.gen_range(0.8f32..=1.8f32) * ss as f32;
                    gaussian_blur(&mask, canvas_w, canvas_h, sig)
                } else {
                    mask.clone()
                };
                for y in 0..canvas_h {
                    let sy = y as isize - dy;
                    if sy < 0 || sy >= canvas_h as isize {
                        continue;
                    }
                    for x in 0..canvas_w {
                        let sx = x as isize - dx;
                        if sx < 0 || sx >= canvas_w as isize {
                            continue;
                        }
                        let a = (shadow_mask[sy as usize * canvas_w + sx as usize] / 255.0) * shadow_alpha;
                        if a > 0.0 {
                            let idx = y * canvas_w + x;
                            bg[idx] = bg[idx] * (1.0 - a) + shadow_lum * a;
                        }
                    }
                }
            }

            // Thick external outline / colored outer glow
            if pastel_panel {
                if rng.gen::<f32>() < 0.55 {
                    let r_px = rng.gen_range(1usize..=2) * ss;
                    let om = max_filter(&mask, canvas_w, canvas_h, r_px);
                    let olum = rng.gen_range(235.0f32..=255.0f32);
                    let oa = rng.gen_range(0.70f32..=0.95f32);
                    for i in 0..bg.len() {
                        let a = (om[i] / 255.0) * oa;
                        bg[i] = bg[i] * (1.0 - a) + olum * a;
                    }
                }
                let fill = rng.gen_range(10.0f32..=75.0f32);
                for i in 0..bg.len() {
                    let a = mask[i] / 255.0;
                    bg[i] = bg[i] * (1.0 - a) + fill * a;
                }
            } else {
                // Colored outer glow (luminous halo on translucent dark panels)
                if rng.gen::<f32>() < 0.35 {
                    let r_px = rng.gen_range(1usize..=2) * ss;
                    let gm = max_filter(&mask, canvas_w, canvas_h, r_px);
                    let sig = rng.gen_range(1.0f32..=2.4f32) * ss as f32;
                    let glow = gaussian_blur(&gm, canvas_w, canvas_h, sig);
                    let glow_lum = rng.gen_range(120.0f32..=245.0f32);
                    let glow_alpha = rng.gen_range(0.35f32..=0.80f32);
                    for i in 0..bg.len() {
                        let a = (glow[i] / 255.0) * glow_alpha;
                        bg[i] = bg[i] * (1.0 - a) + glow_lum * a;
                    }
                }
                if rng.gen::<f32>() < 0.72 {
                    let r_px = rng.gen_range(1usize..=2) * ss;
                    let om = max_filter(&mask, canvas_w, canvas_h, r_px);
                    let olum = rng.gen_range(0.0f32..=32.0f32);
                    let oa = rng.gen_range(0.82f32..=1.0f32);
                    for i in 0..bg.len() {
                        let a = (om[i] / 255.0) * oa;
                        bg[i] = bg[i] * (1.0 - a) + olum * a;
                    }
                }
                let fill = if rng.gen::<f32>() < 0.75 {
                    rng.gen_range(232.0f32..=255.0f32)
                } else {
                    rng.gen_range(180.0f32..=232.0f32)
                };
                for i in 0..bg.len() {
                    let a = mask[i] / 255.0;
                    bg[i] = bg[i] * (1.0 - a) + fill * a;
                }
            }
            bg
        };

        // Optional blur before downsample
        if rng.gen::<f32>() < 0.30 {
            let sig = rng.gen_range(0.25f32..=0.65f32) * ss as f32;
            comp = gaussian_blur(&comp, canvas_w, canvas_h, sig);
        }

        // Box downsample 2x -> [32, out_w]
        let mut down = vec![0.0f32; out_w * out_h];
        for y in 0..out_h {
            for x in 0..out_w {
                let mut sum = 0.0f32;
                for dy in 0..ss {
                    let row = (y * ss + dy) * canvas_w + x * ss;
                    for dx in 0..ss {
                        sum += comp[row + dx];
                    }
                }
                down[y * out_w + x] = sum / (ss * ss) as f32;
            }
        }

        // Optional additive Gaussian noise
        let noise_std = rng.gen_range(0.0f32..=6.5f32);
        if noise_std > 0.5 && rng.gen::<f32>() < 0.55 {
            for v in &mut down {
                *v = (*v + sample_normal(&mut rng) * noise_std).clamp(0.0, 255.0);
            }
        }

        // Optional low-res downsample + upscale (simulates 720p Steam crops upscaled to 32px)
        let mut u8_buf: Vec<u8> = down.iter().map(|&v| v.round().clamp(0.0, 255.0) as u8).collect();
        if rng.gen::<f32>() < if vn_heavy { 0.32 } else { 0.20 } {
            let small_h = rng.gen_range(16usize..=26);
            let small_w = ((out_w * small_h) / out_h).max(8);
            let as_f: Vec<f32> = u8_buf.iter().map(|&v| v as f32).collect();
            let sm = if rng.gen::<bool>() {
                resize_area(&as_f, out_w, out_h, small_w, small_h)
            } else {
                resize_bilinear(&as_f, out_w, out_h, small_w, small_h)
            };
            let sm_u8: Vec<u8> = sm.iter().map(|&v| v.round().clamp(0.0, 255.0) as u8).collect();
            let sm_img = GrayImage::from_raw(small_w as u32, small_h as u32, sm_u8).unwrap();
            let filt = match rng.gen_range(0..3) {
                0 => FilterType::Lanczos3,
                1 => FilterType::CatmullRom,
                _ => FilterType::Triangle,
            };
            u8_buf = image::imageops::resize(&sm_img, out_w as u32, out_h as u32, filt).into_raw();
        }

        // Optional JPEG roundtrip
        if rng.gen::<f32>() < if vn_heavy { 0.28 } else { 0.16 } {
            let q = rng.gen_range(42u8..=88);
            u8_buf = jpeg_roundtrip(&u8_buf, out_w as u32, out_h as u32, q);
        }

        (u8_buf, out_w, char_frames)
    }

    /// Render a padded batch of synthetic lines in parallel using Rayon.
    pub fn render_batch(
        &self,
        batch_size: usize,
        min_len: usize,
        max_len: usize,
        seed: u64,
        vn_heavy: bool,
    ) -> LineBatch {
        self.render_batch_ex(batch_size, min_len, max_len, seed, vn_heavy, 0.15)
    }

    /// Render a padded batch with explicit uniform-vocab probability (for clean-first curriculum).
    pub fn render_batch_ex(
        &self,
        batch_size: usize,
        min_len: usize,
        max_len: usize,
        seed: u64,
        vn_heavy: bool,
        uniform_prob: f32,
    ) -> LineBatch {
        self.render_samples(batch_size, seed, vn_heavy, |_, rng| {
            self.sample_line_target(rng, min_len, max_len, uniform_prob)
        })
    }

    pub fn validation_batch(
        &self,
        size: usize,
        min: usize,
        max: usize,
        vn_heavy: bool,
    ) -> LineBatch {
        self.render_samples(size, 0xDEAD_BEEF, vn_heavy, |i, rng| {
            let n = rng.gen_range(min..=max.max(min)).max(1);
            let pools = [&self.jp_sentences, &self.sc_sentences, &self.tc_sentences];
            let group = i % 5;
            if group < 3 && !pools[group].is_empty() {
                return (
                    sample_dialogue(pools[group], min.max(1), max.max(min).max(1), rng),
                    group as u8 + 1,
                );
            }
            if group == 3 && !self.rare_han.is_empty() {
                return (
                    (0..n)
                        .map(|_| self.pick_from(&self.rare_han, rng))
                        .collect(),
                    0,
                );
            }
            let (mut ids, script) = self.sample_line_target(rng, n, n, 0.0);
            for (id, ch) in ids.iter_mut().zip("……——１２".chars()) {
                if let Some(value) = self.char_id(ch) {
                    *id = value;
                }
            }
            (ids, script)
        })
    }

    fn render_samples(
        &self,
        batch_size: usize,
        seed: u64,
        vn_heavy: bool,
        sample: impl Fn(usize, &mut SmallRng) -> (Vec<usize>, u8) + Sync,
    ) -> LineBatch {
        let items: Vec<(Vec<u8>, usize, Vec<usize>, Vec<usize>, String)> = (0..batch_size)
            .into_par_iter()
            .map(|bi| {
                let sample_seed = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(bi as u64 * 1013 + 17);
                let mut rng = SmallRng::seed_from_u64(sample_seed);
                let (target, script) = sample(bi, &mut rng);
                let text: String = target.iter().map(|&id| self.id_to_char[id]).collect();
                let (img, w, cframes) = self.render_single_line_script(&target, sample_seed ^ 0x517C_C1B7_2722_0A95, vn_heavy, script);
                (img, w, target, cframes, text)
            })
            .collect();

        let max_w = items.iter().map(|it| it.1).max().unwrap_or(64).max(32);
        let padded_w = max_w.div_ceil(4) * 4;
        let max_t = padded_w / 4;

        let mut input = vec![0.0f32; batch_size * 32 * padded_w];
        let mut valid_t = Vec::with_capacity(batch_size);
        let mut targets = Vec::with_capacity(batch_size);
        let mut char_frames = Vec::with_capacity(batch_size);
        let mut texts = Vec::with_capacity(batch_size);

        for (bi, (img, w, tgt, cf, txt)) in items.into_iter().enumerate() {
            // Compute border median for right-padding.
            let mut borders = Vec::with_capacity(64);
            for y in 0..32 {
                borders.push(img[y * w]);
                borders.push(img[y * w + (w - 1)]);
            }
            borders.sort_unstable();
            let pad_val = borders[borders.len() / 2] as f32 / 127.5 - 1.0;

            let dst_b = &mut input[bi * 32 * padded_w..(bi + 1) * 32 * padded_w];
            for y in 0..32 {
                let dst_row = &mut dst_b[y * padded_w..(y + 1) * padded_w];
                let src_row = &img[y * w..(y + 1) * w];
                for x in 0..w {
                    dst_row[x] = src_row[x] as f32 / 127.5 - 1.0;
                }
                for x in w..padded_w {
                    dst_row[x] = pad_val;
                }
            }
            valid_t.push(w.div_ceil(4).min(max_t));
            targets.push(tgt);
            char_frames.push(cf);
            texts.push(txt);
        }

        LineBatch {
            input,
            batch_size,
            width: padded_w,
            valid_t,
            targets,
            char_frames,
            texts,
        }
    }
}
