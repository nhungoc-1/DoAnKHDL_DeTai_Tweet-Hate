/* Client-side Multilingual (EN / VI) Hate Speech Inference Engine for GitHub Pages (100% Serverless, Zero Sleep) */
(function () {
  "use strict";

  const EXAMPLE_SAMPLES = [
    {
      btn: "1. [EN] Bình thường (Đời sống & Công nghệ)",
      text: "Just finished reading an amazing book on machine learning and natural language processing with my friends!",
      lang: "auto",
    },
    {
      btn: "2. [EN] Phản cảm — Racist/Sexist (Đã che)",
      text: "Women do not belong in leadership or engineering roles because they are too emotional and inferior to men.",
      lang: "auto",
    },
    {
      btn: "3. [VI có dấu] Bình thường (Khen ngợi & Thể thao)",
      text: "Đội tuyển bóng đá Việt Nam hôm qua thi đấu rất nỗ lực và đoàn kết, chúc mừng các cầu thủ trẻ!",
      lang: "auto",
    },
    {
      btn: "4. [VI có dấu] Phản cảm — Thù ghét/Xúc phạm (Đã che)",
      text: "Đúng là lũ súc vật óc chó vô học, sống chỉ làm rác rưởi bẩn xã hội chứ không được tích sự gì!",
      lang: "auto",
    },
    {
      btn: "5. [VI không dấu] Nhận diện tự động (Auto ≥3 từ)",
      text: "thang oc cho nay ngu dot va mat day kinh khung cut khoi day ngay",
      lang: "auto",
    },
    {
      btn: "6. [Quá ngắn / Không rõ ngôn ngữ] Kiểm tra cảnh báo",
      text: "ok bro",
      lang: "auto",
    },
  ];

  const VI_ACCENT_CHARS = new Set(
    "àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ".split("")
  );

  let EN_MODEL = null;
  let VI_MODEL = null;
  let META = null;
  let VI_COMPOUND_SET = null;
  let VI_SYLLABLE_SET = null;
  let EN_STOP_SET = null;
  let EN_MASK_REGEX = null;
  let VI_MASK_REGEX = null;
  let LAST_BATCH_CSV = "";

  function escapeRegExp(s) {
    return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  }

  function escapeHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function htmlUnescape(str) {
    const txt = document.createElement("textarea");
    txt.innerHTML = str;
    const pass1 = txt.value;
    txt.innerHTML = pass1;
    return txt.value;
  }

  function hasVietnameseAccents(s) {
    const norm = String(s || "").normalize("NFC").toLowerCase();
    for (let i = 0; i < norm.length; i++) {
      if (VI_ACCENT_CHARS.has(norm[i])) return true;
    }
    return false;
  }

  function isUnaccentedVietnamese(text) {
    if (!text || !VI_MODEL) return false;
    const s = String(text)
      .toLowerCase()
      .replace(/https?:\/\/\S+|www\.\S+|@\w+|[^a-z\s]/g, " ");
    const words = s.split(/\s+/).filter((w) => w.length >= 2);
    if (words.length < 3) return false;

    let enHits = 0;
    for (const w of words) {
      if (EN_STOP_SET.has(w)) enHits++;
    }
    if (enHits >= 2) return false;

    const joined = " " + words.join(" ") + " ";
    for (const [pat] of VI_MODEL.noaccent_phrases) {
      if (joined.includes(" " + pat + " ")) return true;
    }

    let viHits = 0;
    for (const w of words) {
      if (VI_SYLLABLE_SET.has(w) || Object.prototype.hasOwnProperty.call(VI_MODEL.teencode, w)) {
        viHits++;
      }
    }
    return viHits >= 2 && viHits / words.length >= 0.45;
  }

  function restoreUnaccentedVietnamese(s) {
    let padded = " " + s + " ";
    for (const [src, dst] of VI_MODEL.noaccent_phrases) {
      const re = new RegExp("(?<![\\p{L}\\p{N}_])" + escapeRegExp(src) + "(?![\\p{L}\\p{N}_])", "gu");
      padded = padded.replace(re, dst);
    }
    const toks = padded.trim().split(/\s+/).filter(Boolean);
    return toks
      .map((t) => (Object.prototype.hasOwnProperty.call(VI_MODEL.noaccent_words, t) ? VI_MODEL.noaccent_words[t] : t))
      .join(" ");
  }

  function segmentVietnameseCompounds(s) {
    const toks = s.split(/\s+/).filter(Boolean);
    const out = [];
    let i = 0;
    while (i < toks.length) {
      if (toks[i].includes("_")) {
        out.push(toks[i]);
        i++;
        continue;
      }
      let matched = false;
      for (let span = 4; span >= 2; span--) {
        if (i + span <= toks.length) {
          const slice = toks.slice(i, i + span);
          if (slice.some((w) => w.includes("_"))) continue;
          const cand = slice.join(" ");
          if (VI_COMPOUND_SET.has(cand)) {
            out.push(slice.join("_"));
            i += span;
            matched = true;
            break;
          }
        }
      }
      if (!matched) {
        out.push(toks[i]);
        i++;
      }
    }
    return out.join(" ");
  }

  function lemmatizeEN(tok) {
    if (Object.prototype.hasOwnProperty.call(EN_MODEL.lemma_map, tok)) {
      return EN_MODEL.lemma_map[tok];
    }
    if (Object.prototype.hasOwnProperty.call(EN_MODEL.vocab, tok)) {
      return tok;
    }
    if (tok.length > 4 && tok.endsWith("ies")) {
      const cand = tok.slice(0, -3) + "y";
      if (Object.prototype.hasOwnProperty.call(EN_MODEL.vocab, cand)) return cand;
    }
    if (tok.length > 4 && tok.endsWith("es")) {
      const c1 = tok.slice(0, -2);
      if (Object.prototype.hasOwnProperty.call(EN_MODEL.vocab, c1)) return c1;
      const c2 = tok.slice(0, -1);
      if (Object.prototype.hasOwnProperty.call(EN_MODEL.vocab, c2)) return c2;
    }
    if (tok.length > 3 && tok.endsWith("s") && !tok.endsWith("ss")) {
      const cand = tok.slice(0, -1);
      if (Object.prototype.hasOwnProperty.call(EN_MODEL.vocab, cand)) return cand;
    }
    if (tok.length > 5 && tok.endsWith("ing")) {
      const c1 = tok.slice(0, -3);
      if (Object.prototype.hasOwnProperty.call(EN_MODEL.vocab, c1)) return c1;
      const c2 = c1 + "e";
      if (Object.prototype.hasOwnProperty.call(EN_MODEL.vocab, c2)) return c2;
    }
    if (tok.length > 4 && tok.endsWith("ed")) {
      const c1 = tok.slice(0, -2);
      if (Object.prototype.hasOwnProperty.call(EN_MODEL.vocab, c1)) return c1;
      const c2 = tok.slice(0, -1);
      if (Object.prototype.hasOwnProperty.call(EN_MODEL.vocab, c2)) return c2;
    }
    return tok;
  }

  function cleanTextEN(raw) {
    if (raw == null) return "";
    let s = String(raw).trim();
    if (!s) return "";
    s = htmlUnescape(s).toLowerCase();
    s = s.replace(/https?:\/\/\S+|www\.\S+/gi, " ");
    s = s.replace(/@\w+/g, " ");
    s = s.replace(/\brt\b/gi, " ");
    s = s.replace(/#(\w+)/g, "$1");
    s = s.replace(/([a-z])\1{2,}/g, "$1$1");
    s = s.replace(/[^a-z'\s]+/g, " ");
    s = s.replace(/(?<![a-z])'|'(?![a-z])/g, " ");
    const tokens = s
      .split(/\s+/)
      .filter((t) => t.length > 1 || t === "i" || t === "a")
      .map(lemmatizeEN);
    return tokens.join(" ");
  }

  function cleanTextVI(raw) {
    if (raw == null) return "";
    let s = String(raw).trim();
    if (!s) return "";
    s = htmlUnescape(s).normalize("NFC").toLowerCase();
    s = s.replace(/https?:\/\/\S+|www\.\S+/gi, " ");
    s = s.replace(/@\w+/g, " ");
    s = s.replace(/\bđ\.m\b/g, "đm").replace(/\bd\.m\b/g, "đm").replace(/\bv\.l\b/g, "vl");
    s = s.replace(/(\p{L})\1{2,}/gu, "$1$1");
    s = s.replace(/_/g, " ");
    s = s.replace(/[^\p{L}\p{N}\s]/gu, " ");

    const rawToks = s.split(/\s+/).filter(Boolean);
    const expanded = [];
    for (const tok of rawToks) {
      if (Object.prototype.hasOwnProperty.call(VI_MODEL.teencode, tok)) {
        expanded.push(...VI_MODEL.teencode[tok].split(/\s+/));
      } else {
        expanded.push(tok);
      }
    }
    s = expanded.join(" ").trim();
    if (!s) return "";

    if (!hasVietnameseAccents(s) && isUnaccentedVietnamese(s)) {
      s = restoreUnaccentedVietnamese(s);
    }
    s = segmentVietnameseCompounds(s);
    return s.replace(/\s+/g, " ").trim();
  }

  function maskProfanityEN(text) {
    if (!text) return "";
    if (!EN_MASK_REGEX) return String(text);
    return String(text).replace(EN_MASK_REGEX, (m) => {
      if (m.length <= 2) return m[0] + "*".repeat(m.length - 1);
      return m[0] + "*".repeat(m.length - 2) + m[m.length - 1];
    });
  }

  function maskProfanityVI(text) {
    if (!text) return "";
    if (!VI_MASK_REGEX) return String(text);
    return String(text)
      .normalize("NFC")
      .replace(VI_MASK_REGEX, (m) => m[0] + "***");
  }

  function detectLang(text) {
    if (text == null) return "unknown";
    const s = String(text).trim();
    if (!s) return "unknown";

    if (hasVietnameseAccents(s)) return "vi";

    const sClean = s.replace(/https?:\/\/\S+|www\.\S+|@\w+|[^a-zA-Z\s]/g, " ");
    const words = sClean.split(/\s+/).filter((w) => w.length >= 2);
    const alphaChars = words.reduce((acc, w) => acc + w.length, 0);
    if (words.length < 3 || alphaChars < 10) return "unknown";

    if (isUnaccentedVietnamese(s)) return "vi";

    const lowWords = words.map((w) => w.toLowerCase());
    let enKnown = 0;
    let stopHits = 0;
    for (const w of lowWords) {
      const lem = lemmatizeEN(w);
      if (EN_STOP_SET.has(w)) stopHits++;
      if (EN_STOP_SET.has(w) || Object.prototype.hasOwnProperty.call(EN_MODEL.vocab, w) || Object.prototype.hasOwnProperty.call(EN_MODEL.vocab, lem)) {
        enKnown++;
      }
    }
    if (stopHits >= 1 || enKnown / lowWords.length >= 0.5) {
      return "en";
    }
    return "unknown";
  }

  function predictEN(raw) {
    const rawTrunc = String(raw || "").slice(0, 1000);
    const cleaned = cleanTextEN(rawTrunc);
    const thr = EN_MODEL.threshold;
    if (!cleaned) {
      return { label: 0, score: 0.0, threshold: thr, clean_text: "", top_terms: [] };
    }

    const toks = cleaned.match(/\b[a-z0-9_]{2,}\b/g) || [];
    const counts = new Map();
    for (let k = EN_MODEL.ngram_min; k <= EN_MODEL.ngram_max; k++) {
      for (let i = 0; i <= toks.length - k; i++) {
        const ng = toks.slice(i, i + k).join(" ");
        if (Object.prototype.hasOwnProperty.call(EN_MODEL.vocab, ng)) {
          counts.set(ng, (counts.get(ng) || 0) + 1);
        }
      }
    }

    if (counts.size === 0) {
      let pSum = 0.0;
      for (const cal of EN_MODEL.calibrators) {
        pSum += 1.0 / (1.0 + Math.exp(cal.a * cal.intercept + cal.b));
      }
      const sc = pSum / EN_MODEL.calibrators.length;
      return {
        label: sc >= thr ? 1 : 0,
        score: Number(sc.toFixed(4)),
        threshold: thr,
        clean_text: cleaned,
        top_terms: [],
      };
    }

    let normSq = 0.0;
    const rawTf = new Map();
    for (const [ng, c] of counts.entries()) {
      const idf = EN_MODEL.vocab[ng][0];
      const v = (1.0 + Math.log(c)) * idf;
      rawTf.set(ng, v);
      normSq += v * v;
    }
    const invNorm = 1.0 / Math.sqrt(normSq);

    let pSum = 0.0;
    for (let ci = 0; ci < EN_MODEL.calibrators.length; ci++) {
      const cal = EN_MODEL.calibrators[ci];
      let dec = cal.intercept;
      for (const [ng, v] of rawTf.entries()) {
        dec += v * invNorm * EN_MODEL.vocab[ng][1 + ci];
      }
      pSum += 1.0 / (1.0 + Math.exp(cal.a * dec + cal.b));
    }
    const score = pSum / EN_MODEL.calibrators.length;

    const contribs = [];
    for (const [ng, v] of rawTf.entries()) {
      const avgW = EN_MODEL.vocab[ng][4];
      const val = v * invNorm * avgW;
      contribs.push([maskProfanityEN(ng), Number(val.toFixed(4))]);
    }
    contribs.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));

    return {
      label: score >= thr ? 1 : 0,
      score: Number(score.toFixed(4)),
      threshold: thr,
      clean_text: cleaned,
      top_terms: contribs.slice(0, 8),
    };
  }

  function predictVI(raw) {
    const rawTrunc = String(raw || "").slice(0, 1000);
    const cleaned = cleanTextVI(rawTrunc);
    const thr = VI_MODEL.threshold;
    if (!cleaned) {
      return { label: 0, score: 0.0, threshold: thr, clean_text: "", top_terms: [] };
    }

    const toks = cleaned.match(/[\p{L}\p{N}_]+/gu) || [];
    const wCounts = new Map();
    for (let k = 1; k <= 2; k++) {
      for (let i = 0; i <= toks.length - k; i++) {
        const ng = toks.slice(i, i + k).join(" ");
        if (Object.prototype.hasOwnProperty.call(VI_MODEL.word_vocab, ng)) {
          wCounts.set(ng, (wCounts.get(ng) || 0) + 1);
        }
      }
    }

    let logit = VI_MODEL.intercept;
    const contribs = [];

    if (wCounts.size > 0) {
      let normSq = 0.0;
      const wTf = new Map();
      for (const [ng, c] of wCounts.entries()) {
        const v = (1.0 + Math.log(c)) * VI_MODEL.word_vocab[ng][0];
        wTf.set(ng, v);
        normSq += v * v;
      }
      const invNorm = 1.0 / Math.sqrt(normSq);
      for (const [ng, v] of wTf.entries()) {
        const w = VI_MODEL.word_vocab[ng][1];
        const contrib = v * invNorm * w;
        logit += contrib;
        contribs.push([maskProfanityVI(ng), Number(contrib.toFixed(4))]);
      }
    }

    const cCounts = new Map();
    const spaceWords = cleaned.split(/\s+/).filter(Boolean);
    for (const w of spaceWords) {
      const pw = ` ${w} `;
      for (let k = 2; k <= 5; k++) {
        for (let i = 0; i <= pw.length - k; i++) {
          const cg = pw.slice(i, i + k);
          if (Object.prototype.hasOwnProperty.call(VI_MODEL.char_vocab, cg)) {
            cCounts.set(cg, (cCounts.get(cg) || 0) + 1);
          }
        }
      }
    }

    if (cCounts.size > 0) {
      let normSq = 0.0;
      const cTf = new Map();
      for (const [cg, c] of cCounts.entries()) {
        const v = (1.0 + Math.log(c)) * VI_MODEL.char_vocab[cg][0];
        cTf.set(cg, v);
        normSq += v * v;
      }
      const invNorm = 1.0 / Math.sqrt(normSq);
      for (const [cg, v] of cTf.entries()) {
        logit += v * invNorm * VI_MODEL.char_vocab[cg][1];
      }
    }

    const score = 1.0 / (1.0 + Math.exp(-logit));
    contribs.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));

    return {
      label: score >= thr ? 1 : 0,
      score: Number(score.toFixed(4)),
      threshold: thr,
      clean_text: cleaned,
      top_terms: contribs.slice(0, 8),
    };
  }

  function predictMulti(text, langMode) {
    const s = String(text || "").trim();
    if (!s) {
      return {
        status: "empty",
        warning: "Văn bản rỗng hoặc chỉ chứa khoảng trắng! Vui lòng nhập nội dung cần kiểm tra.",
      };
    }

    let chosen = langMode || "auto";
    if (chosen === "auto") {
      chosen = detectLang(s);
      if (chosen === "unknown") {
        return {
          status: "unknown_lang",
          lang: "unknown",
          warning:
            "Không xác định được ngôn ngữ tự động (văn bản quá ngắn <3 từ hoặc không rõ ngôn ngữ). Vui lòng chọn ngôn ngữ thủ công (English / Tiếng Việt) ở trên!",
        };
      }
    }

    if (chosen === "vi") {
      const r = predictVI(s);
      return {
        status: "ok",
        lang: "vi",
        model_used: "models/vi/best_vi_bin_a.joblib",
        definition: "Ngôn từ thù ghét / xúc phạm cá nhân hoặc nhóm (ViHSD — Luu et al., 2021)",
        ...r,
      };
    }

    const r = predictEN(s);
    return {
      status: "ok",
      lang: "en",
      model_used: "models/best_model.joblib",
      definition: "Phân biệt chủng tộc / giới tính (Racist / Sexist Tweet — Analytics Vidhya)",
      ...r,
    };
  }

  function renderSinglePrediction() {
    const raw = document.getElementById("single-input").value;
    const langRadio = document.querySelector('input[name="lang-mode"]:checked');
    const langMode = langRadio ? langRadio.value : "auto";
    const outBox = document.getElementById("single-result");

    if (!EN_MODEL || !VI_MODEL) {
      outBox.innerHTML = `<div class="alert alert-warn">⏳ Đang tải bộ trọng số mô hình AI...</div>`;
      return;
    }

    const res = predictMulti(raw, langMode);
    if (res.status !== "ok") {
      outBox.innerHTML = `<div class="alert alert-warn">⚠️ <strong>CẢNH BÁO KHÔNG DỰ ĐOÁN:</strong> ${escapeHtml(res.warning)}</div>`;
      return;
    }

    const score = res.score;
    const thr = res.threshold;
    const diff = score - thr;
    const diffStr = (diff >= 0 ? "+" : "") + diff.toFixed(4);
    const pct = Math.min(Math.max(score * 100, 0), 100).toFixed(1);
    const maskFn = res.lang === "vi" ? maskProfanityVI : maskProfanityEN;

    const statusHtml =
      res.label === 1
        ? `<div class="alert alert-danger">
            <div class="res-title">🚨 KẾT QUẢ: ${
              res.lang === "vi"
                ? "PHẢN CẢM — THÙ GHÉT / XÚC PHẠM (Nhãn = 1)"
                : "PHẢN CẢM — PHÂN BIỆT CHỦNG TỘC / GIỚI TÍNH (Nhãn = 1)"
            }</div>
            <div>• <strong>Điểm xác suất mô hình:</strong> <code>${score.toFixed(4)}</code> (Ngưỡng quyết định: <code>${thr.toFixed(4)}</code>)</div>
            <div>• <strong>Đánh giá:</strong> Điểm vượt ngưỡng <code>${thr.toFixed(4)}</code> (<code>${diffStr}</code>).</div>
           </div>`
        : `<div class="alert alert-success">
            <div class="res-title">✅ KẾT QUẢ: BÌNH THƯỜNG / SẠCH (Nhãn = 0)</div>
            <div>• <strong>Điểm xác suất mô hình:</strong> <code>${score.toFixed(4)}</code> (Ngưỡng quyết định: <code>${thr.toFixed(4)}</code>)</div>
            <div>• <strong>Đánh giá:</strong> Điểm thấp hơn ngưỡng <code>${thr.toFixed(4)}</code> (<code>${diffStr}</code>).</div>
           </div>`;

    let termsHtml = "";
    if (!res.top_terms || res.top_terms.length === 0) {
      termsHtml = `<div class="muted-box">Không có từ khóa đặc trưng nào nằm trong từ điển (hoặc chỉ khớp char n-gram).</div>`;
    } else {
      termsHtml = `<ul class="term-list">` +
        res.top_terms
          .map(([term, w]) => {
            if (w > 0) {
              return `<li class="term-pos"><strong>+${escapeHtml(term)}</strong> (<code>+${w.toFixed(3)}</code> ↑ Phản cảm / Thù ghét)</li>`;
            }
            return `<li class="term-neg"><strong>${escapeHtml(term)}</strong> (<code>${w.toFixed(3)}</code> ↓ Bình thường)</li>`;
          })
          .join("") +
        `</ul>`;
    }

    outBox.innerHTML = `
      <div class="res-grid">
        <div>
          <div class="meta-line">
            <strong>Ngôn ngữ xử lý:</strong> <code>${res.lang.toUpperCase()}</code> |
            <strong>Mô hình đã dùng:</strong> <code>${escapeHtml(res.model_used)}</code><br/>
            <strong>Định nghĩa nhãn:</strong> <em>${escapeHtml(res.definition)}</em>
          </div>
          ${statusHtml}
          <div class="prog-label"><strong>Thanh mức độ rủi ro so với ngưỡng quyết định (<code>${thr.toFixed(3)}</code>):</strong></div>
          <div class="prog-wrap">
            <div class="prog-bar ${res.label === 1 ? "prog-danger" : "prog-safe"}" style="width:${pct}%"></div>
            <div class="prog-marker" style="left:${(thr * 100).toFixed(1)}%" title="Ngưỡng ${thr}"></div>
          </div>
          <div class="clean-preview">
            <strong>Văn bản sau làm sạch / tách từ:</strong> <code>${escapeHtml(maskFn(res.clean_text))}</code>
          </div>
        </div>
        <div>
          <h4 style="margin-bottom:0.6rem;">🔎 Giải thích đóng góp đặc trưng (Top-8 Terms: <code>TF-IDF × Hệ số</code>)</h4>
          ${termsHtml}
        </div>
      </div>
    `;
  }

  function parseCSV(csvText) {
    const rows = [];
    let row = [];
    let cur = "";
    let inQuotes = false;
    const s = csvText.replace(/^\uFEFF/, "");

    for (let i = 0; i < s.length; i++) {
      const ch = s[i];
      if (inQuotes) {
        if (ch === '"') {
          if (s[i + 1] === '"') {
            cur += '"';
            i++;
          } else {
            inQuotes = false;
          }
        } else {
          cur += ch;
        }
      } else {
        if (ch === '"') {
          inQuotes = true;
        } else if (ch === ",") {
          row.push(cur);
          cur = "";
        } else if (ch === "\n" || ch === "\r") {
          if (ch === "\r" && s[i + 1] === "\n") i++;
          row.push(cur);
          if (row.length > 1 || row[0] !== "") rows.push(row);
          row = [];
          cur = "";
        } else {
          cur += ch;
        }
      }
    }
    if (cur.length > 0 || row.length > 0) {
      row.push(cur);
      if (row.length > 1 || row[0] !== "") rows.push(row);
    }
    if (rows.length < 2) return { headers: [], records: [] };
    const headers = rows[0].map((h) => h.trim());
    const records = rows.slice(1).map((r) => {
      const obj = {};
      headers.forEach((h, idx) => {
        obj[h] = r[idx] ?? "";
      });
      return obj;
    });
    return { headers, records };
  }

  function runBatchTexts(texts, batchLangMode) {
    const outBox = document.getElementById("batch-result");
    const sliced = texts.slice(0, 20000);
    let nPos = 0;
    let nNeg = 0;
    let nNa = 0;

    const results = sliced.map((txt, idx) => {
      const r = predictMulti(txt, batchLangMode);
      if (r.status !== "ok") {
        nNa++;
        return {
          idx: idx + 1,
          text: txt,
          text_clean: "",
          lang: "unknown",
          model_used: "none",
          score: "NA",
          threshold: "NA",
          label: "NA",
          label_name: "Không rõ ngôn ngữ",
        };
      }
      if (r.label === 1) nPos++;
      else nNeg++;
      const posName = r.lang === "vi" ? "Thù ghét/Xúc phạm (VI)" : "Phản cảm Racist/Sexist (EN)";
      return {
        idx: idx + 1,
        text: txt,
        text_clean: r.clean_text,
        lang: r.lang,
        model_used: r.model_used,
        score: r.score.toFixed(4),
        threshold: r.threshold.toFixed(4),
        label: r.label,
        label_name: r.label === 1 ? posName : "Bình thường",
      };
    });

    const csvLines = [
      ["text", "text_clean", "lang", "model_used", "score", "threshold", "label", "label_name"].join(","),
    ];
    for (const r of results) {
      const esc = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
      csvLines.push(
        [esc(r.text), esc(r.text_clean), r.lang, r.model_used, r.score, r.threshold, r.label, esc(r.label_name)].join(",")
      );
    }
    LAST_BATCH_CSV = "\uFEFF" + csvLines.join("\n");

    const previewRows = results
      .slice(0, 200)
      .map((r) => {
        const maskFn = r.lang === "vi" ? maskProfanityVI : maskProfanityEN;
        const badgeCls = r.label === 1 ? "badge-pos" : r.label === 0 ? "badge-neg" : "badge-na";
        return `<tr>
          <td>${r.idx}</td>
          <td>${escapeHtml(maskFn(r.text))}</td>
          <td><code>${r.lang.toUpperCase()}</code></td>
          <td><code>${r.score}</code></td>
          <td><span class="tbl-badge ${badgeCls}">${escapeHtml(r.label_name)}</span></td>
        </tr>`;
      })
      .join("");

    outBox.innerHTML = `
      <div class="kpi-4">
        <div class="kpi"><div class="val">${results.length.toLocaleString()}</div><div class="lbl">Tổng số dòng</div></div>
        <div class="kpi"><div class="val" style="color:#15803d">${nNeg.toLocaleString()}</div><div class="lbl">Bình thường (Nhãn 0)</div></div>
        <div class="kpi"><div class="val" style="color:#dc2626">${nPos.toLocaleString()}</div><div class="lbl">Phản cảm / Thù ghét (Nhãn 1)</div></div>
        <div class="kpi"><div class="val" style="color:#64748b">${nNa.toLocaleString()}</div><div class="lbl">Không rõ ngôn ngữ (NA)</div></div>
      </div>
      <div style="margin:0.85rem 0; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
        <span style="font-size:0.88rem; color:#475569;">Hiển thị ${Math.min(results.length, 200)} dòng đầu (đã che từ nhạy cảm trên giao diện):</span>
        <button id="download-csv-btn" class="btn btn-primary" type="button">⬇️ Tải xuống kết quả phân loại (.csv)</button>
      </div>
      <div class="table-scroll">
        <table>
          <thead>
            <tr><th>#</th><th>Nội dung (Đã che từ tục)</th><th>Ngôn ngữ</th><th>Xác suất</th><th>Kết luận</th></tr>
          </thead>
          <tbody>${previewRows}</tbody>
        </table>
      </div>
    `;

    document.getElementById("download-csv-btn").addEventListener("click", () => {
      const blob = new Blob([LAST_BATCH_CSV], { type: "text/csv;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "ket_qua_phan_loai_da_ngon_ngu.csv";
      a.click();
      URL.revokeObjectURL(url);
    });
  }

  function renderStatsTab() {
    if (!META) return;
    const enBox = document.getElementById("stats-en-table");
    const viBox = document.getElementById("stats-vi-table");

    if (enBox && META.en_stats && META.en_stats.comparison) {
      const rows = META.en_stats.comparison
        .map(
          (r) => `<tr>
            <td><strong>${escapeHtml(r.model_name || r.model)}</strong></td>
            <td><code>${escapeHtml(r.vectorizer || "")}</code></td>
            <td><strong>${Number(r.val_f1 || r.f1_pos || 0).toFixed(4)}</strong></td>
            <td>${Number(r.val_pr_auc || r.pr_auc || 0).toFixed(4)}</td>
            <td>${Number(r.val_roc_auc || r.roc_auc || 0).toFixed(4)}</td>
          </tr>`
        )
        .join("");
      enBox.innerHTML = `
        <div class="table-scroll" style="max-height:270px;">
          <table>
            <thead><tr><th>Mô hình</th><th>Đặc trưng</th><th>Val F1</th><th>PR-AUC</th><th>ROC-AUC</th></tr></thead>
            <tbody>${rows}</tbody>
          </table>
        </div>`;
    }

    if (viBox && META.vi_stats && META.vi_stats.comparison) {
      const rows = META.vi_stats.comparison
        .slice(0, 18)
        .map(
          (r) => `<tr>
            <td><code>${escapeHtml(r.task)}</code></td>
            <td><strong>${escapeHtml(r.model_name)}</strong></td>
            <td><code>${escapeHtml(r.vectorizer)}</code></td>
            <td><strong>${Number(r.primary_metric || 0).toFixed(4)}</strong></td>
            <td>${Number(r.pr_auc || r.accuracy || 0).toFixed(4)}</td>
          </tr>`
        )
        .join("");
      viBox.innerHTML = `
        <div class="table-scroll" style="max-height:270px;">
          <table>
            <thead><tr><th>Task</th><th>Mô hình</th><th>Vectorizer</th><th>Dev F1</th><th>PR-AUC / Acc</th></tr></thead>
            <tbody>${rows}</tbody>
          </table>
        </div>`;
    }
  }

  function setupUI() {
    // Tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        document.getElementById(btn.dataset.target).classList.add("active");
      });
    });

    // Example buttons
    const exWrap = document.getElementById("example-buttons");
    EXAMPLE_SAMPLES.forEach((ex) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "sample-btn";
      b.textContent = ex.btn;
      b.addEventListener("click", () => {
        document.getElementById("single-input").value = ex.text;
        const r = document.querySelector(`input[name="lang-mode"][value="${ex.lang}"]`);
        if (r) r.checked = true;
        renderSinglePrediction();
      });
      exWrap.appendChild(b);
    });

    document.getElementById("analyze-btn").addEventListener("click", renderSinglePrediction);
    document.querySelectorAll('input[name="lang-mode"]').forEach((r) => {
      r.addEventListener("change", renderSinglePrediction);
    });

    // Batch buttons
    document.getElementById("btn-sample-en").addEventListener("click", () => {
      if (!META) return;
      const mode = document.querySelector('input[name="batch-lang-mode"]:checked').value;
      runBatchTexts(
        META.samples_en_100.map((x) => x.text),
        mode
      );
    });

    document.getElementById("btn-sample-vi").addEventListener("click", () => {
      if (!META) return;
      const mode = document.querySelector('input[name="batch-lang-mode"]:checked').value;
      runBatchTexts(
        META.samples_vi_100.map((x) => x.text),
        mode
      );
    });

    document.getElementById("csv-file-input").addEventListener("change", (ev) => {
      const file = ev.target.files && ev.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (e) => {
        const parsed = parseCSV(String(e.target.result || ""));
        const cands = ["text", "tweet", "free_text", "clean_text", "clean_comment"];
        let foundCol = null;
        for (const c of cands) {
          const match = parsed.headers.find((h) => h.toLowerCase() === c);
          if (match) {
            foundCol = match;
            break;
          }
        }
        if (!foundCol) {
          document.getElementById("batch-result").innerHTML = `<div class="alert alert-danger">Không tìm thấy cột văn bản (<code>text</code>, <code>tweet</code>, <code>free_text</code>, <code>clean_text</code>)! Các cột hiện có: <code>${escapeHtml(parsed.headers.join(", "))}</code></div>`;
          return;
        }
        const mode = document.querySelector('input[name="batch-lang-mode"]:checked').value;
        runBatchTexts(
          parsed.records.map((r) => r[foundCol] || ""),
          mode
        );
      };
      reader.readAsText(file, "utf-8");
    });
  }

  async function init() {
    setupUI();
    const statusBanner = document.getElementById("model-status");
    try {
      const [enRes, viRes, metaRes] = await Promise.all([
        fetch("./models/en_model.json"),
        fetch("./models/vi_model.json"),
        fetch("./models/meta_and_samples.json"),
      ]);
      if (!enRes.ok || !viRes.ok || !metaRes.ok) {
        throw new Error("Không tải được file JSON mô hình trong thư mục models/");
      }
      [EN_MODEL, VI_MODEL, META] = await Promise.all([enRes.json(), viRes.json(), metaRes.json()]);

      VI_COMPOUND_SET = new Set(VI_MODEL.compounds);
      VI_SYLLABLE_SET = new Set(VI_MODEL.vi_noaccent_syllables);
      EN_STOP_SET = new Set(VI_MODEL.en_common_stopwords);

      if (EN_MODEL.mask_words && EN_MODEL.mask_words.length > 0) {
        EN_MASK_REGEX = new RegExp("\\b(" + EN_MODEL.mask_words.map(escapeRegExp).join("|") + ")\\b", "gi");
      }
      if (VI_MODEL.mask_words && VI_MODEL.mask_words.length > 0) {
        VI_MASK_REGEX = new RegExp(
          "(?<![\\p{L}\\p{N}_])(" + VI_MODEL.mask_words.map(escapeRegExp).join("|") + ")(?![\\p{L}\\p{N}_])",
          "giu"
        );
      }

      statusBanner.className = "status-pill status-ready";
      statusBanner.textContent = "🟢 2 Mô hình Tối ưu (EN Linear SVM + VI Logistic Regression) đã sẵn sàng — Hoạt động 24/7 không bao giờ ngủ";

      document.getElementById("single-input").value = EXAMPLE_SAMPLES[0].text;
      renderSinglePrediction();
      renderStatsTab();
    } catch (err) {
      statusBanner.className = "status-pill status-err";
      statusBanner.textContent = "⚠️ Lỗi tải mô hình: " + err.message;
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
