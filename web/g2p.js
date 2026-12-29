/* Chinese G2P for the offline web demo: text -> pinyin token string ("jin1 tian1 ...").
 * Mirrors awa-cn/cn_frontend.py + make_tokens.py (dictionary generated from pypinyin).
 * Works in browser (window.CnG2P) and Node (module.exports). */
(function (root) {
  'use strict';

  var DIGITS = '零一二三四五六七八九';
  var UNITS = ['', '十', '百', '千', '万', '亿'];
  var PAUSE = '，,、；;：:。.…—';
  var QUES = '？?';
  var EXCL = '！!';

  function numToCn(n) {
    if (n === 0) return '零';
    var s = String(n), out = [], zeroPending = false, L = s.length;
    for (var i = 0; i < L; i++) {
      var d = s.charCodeAt(i) - 48, pos = L - 1 - i;
      if (d === 0) { zeroPending = true; continue; }
      if (zeroPending && out.length) out.push('零');
      zeroPending = false;
      if (pos >= 5) { out.push(DIGITS[d]); continue; }
      out.push(DIGITS[d] + UNITS[pos]);
    }
    return out.join('').replace(/^一十/, '十');
  }

  function normalizeText(text) {
    text = text.replace(/(\d{4})(?=年)/g, function (m) {
      var r = '';
      for (var i = 0; i < 4; i++) r += DIGITS[m.charCodeAt(i) - 48];
      return r + '年';
    });
    text = text.replace(/(\d+(?:\.\d+)?)%/g, function (m, g) {
      return '百分之' + numToCn(Math.trunc(parseFloat(g)));
    });
    text = text.replace(/\d+(?:\.\d+)?/g, function (s) {
      if (s.indexOf('.') >= 0) {
        var p = s.split('.');
        var r = '';
        for (var i = 0; i < p[1].length; i++) r += DIGITS[p[1].charCodeAt(i) - 48];
        return numToCn(parseInt(p[0], 10)) + '点' + r;
      }
      return numToCn(parseInt(s, 10));
    });
    return text;
  }

  // ---- dictionary ----
  var charMap = null, phraseMap = null, maxPhraseLen = 1;

  function init(charsStr, phrasesStr) {
    charMap = Object.create(null);
    phraseMap = Object.create(null);
    var i = 0, n = charsStr.length;
    while (i < n) {
      var ch = charsStr[i++];
      var j = i;
      while (j < n && charsStr.charCodeAt(j) < 128) j++;
      charMap[ch] = charsStr.slice(i, j);
      i = j;
    }
    if (phrasesStr) {
      var items = phrasesStr.split('|');
      for (var k = 0; k < items.length; k++) {
        var it = items[k];
        var c = it.indexOf(':');
        if (c <= 0) continue;
        var w = it.slice(0, c), py = it.slice(c + 1).split(' ');
        phraseMap[w] = py;
        if (w.length > maxPhraseLen) maxPhraseLen = w.length;
      }
    }
  }

  function ensureInit() {
    if (!charMap) {
      if (typeof window === 'undefined' || !window.CN_CHARS) throw new Error('cn_dict.js not loaded');
      init(window.CN_CHARS, window.CN_PHRASES || '');
    }
  }

  // chunk: pure Chinese run -> [[base, tone], ...]
  function g2pChunk(chunk) {
    ensureInit();
    var out = [], i = 0, n = chunk.length;
    while (i < n) {
      var matched = null;
      var maxL = Math.min(maxPhraseLen, n - i);
      for (var L = maxL; L >= 2; L--) {
        var w = chunk.substr(i, L);
        if (phraseMap[w]) { matched = phraseMap[w]; i += L; break; }
      }
      if (matched) {
        for (var k = 0; k < matched.length; k++) {
          out.push([matched[k].slice(0, -1), +matched[k].slice(-1)]);
        }
        continue;
      }
      var ch = chunk[i++];
      var py = charMap[ch];
      if (py) out.push([py.slice(0, -1), +py.slice(-1)]);
    }
    return out;
  }

  function applyToneSandhi(syls) {
    var s = syls.map(function (x) { return [x[0], x[1]]; });
    var n = s.length, i;
    for (i = 0; i < n; i++) {
      var p = s[i][0], t = s[i][1];
      var nxt = i + 1 < n ? s[i + 1][1] : null;
      if (p === 'yi' && t === 1 && nxt !== null) {
        s[i][1] = (nxt === 1 || nxt === 2 || nxt === 3) ? 4 : (nxt === 4 ? 2 : 1);
      }
      if (p === 'bu' && t === 4 && nxt === 4) s[i][1] = 2;
    }
    i = 0;
    while (i + 1 < n) {
      if (s[i][1] === 3 && s[i + 1][1] === 3) { s[i][1] = 2; i += 2; }
      else i++;
    }
    return s;
  }

  var PART_RE = /[\u4e00-\u9fff]+|[，,、；;：:。.…—]+|[？?]+|[！!]+|\S/g;

  function textToTokens(text) {
    ensureInit();
    var norm = normalizeText(String(text));
    var parts = norm.match(PART_RE) || [];
    var out = [];
    for (var i = 0; i < parts.length; i++) {
      var part = parts[i];
      if (/^[\u4e00-\u9fff]+$/.test(part)) {
        var syls = applyToneSandhi(g2pChunk(part));
        for (var k = 0; k < syls.length; k++) out.push(syls[k][0] + syls[k][1]);
      } else if (QUES.indexOf(part[0]) >= 0) {
        out.push('?');
      } else if (EXCL.indexOf(part[0]) >= 0) {
        out.push('!');
      } else {
        out.push(',');
      }
    }
    return out.join(' ');
  }

  var api = { init: init, normalizeText: normalizeText, textToTokens: textToTokens, g2pChunk: g2pChunk, applyToneSandhi: applyToneSandhi };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.CnG2P = api;
})(typeof window !== 'undefined' ? window : globalThis);
