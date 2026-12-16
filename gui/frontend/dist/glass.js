/* Liquid glass canvas refraction: every glass surface owns a <canvas> that
   shows the page wallpaper displaced at the surface rim (see the CSS
   comment above the .lg-clone rules). The wallpaper is static, so the
   scene canvas is painted once per resize; each surface re-renders only
   when its viewport rect or the scene changes, and only while visible. */(function(){
  "use strict";
  /* Pixel test runs only in the demo harness (?demo=glass), never on
     every slider tick or at load: it re-renders the sidebar 3 times. */
  var DEBUG_GLASS = (function(){ try{ return new URLSearchParams(location.search).get('demo') === 'glass'; }catch(e){ return false; } })();
  var SCALE = 0.5;   /* scene pixels per CSS px: half res, upscaled by CSS */
  var currentAmp = 22, currentCanvasOpacity = 1, currentGlassValue = 0;
  var BAND = 30;     /* rim band (CSS px) where displacement applies:
                        narrow, so the warp concentrates right at the
                        curved rim like the references, centre untouched */
  var AMP = 34;      /* max displacement at the very rim (CSS px).
                        Raised from 22: the stronger edge warp is what
                        the references show, and the falloff below is
                        cubic now, so the extra amplitude bends the rim
                        hard without reaching the centre. The dot swing
                        is still capped by dot alpha, so this is as far
                        as the canvas pass goes; the SVG pill still
                        out-magnifies it on small lenses. */
  var glassMode = document.documentElement.getAttribute('data-glass') || 'liquid';
  var lgEnabled = glassMode === 'liquid'; /* window.__lg.setEnabled flips this off/on */

  /* ---- scene: the ambient wallpaper, painted once per viewport size ---- */
  var scene = document.createElement('canvas');
  var sctx = scene.getContext('2d', { willReadFrequently: true });
  var sceneW = 0, sceneH = 0, sceneData = null, sceneVersion = 0, sceneDirty = true;

  function hexA(hex, a){
    var r = parseInt(hex.slice(1, 3), 16), g = parseInt(hex.slice(3, 5), 16), b = parseInt(hex.slice(5, 7), 16);
    return 'rgba(' + r + ',' + g + ',' + b + ',' + a + ')';
  }
  function wash(c, cx, cy, rx, ry, color){
    var g = c.createRadialGradient(0, 0, 0, 0, 0, 1);
    g.addColorStop(0, color);
    g.addColorStop(0.6, 'rgba(255,255,255,0)');
    g.addColorStop(1, 'rgba(255,255,255,0)');
    c.save(); c.translate(cx, cy); c.scale(rx, ry); c.fillStyle = g; c.fillRect(-1, -1, 2, 2); c.restore();
  }
  function blob(c, cx, cy, r, c1, c2, alpha){
    /* CSS blob: a solid disc (c1 to c2 at 72%) softened by a 36-44px blur.
       A radial gradient fading c2 to transparent over the outer half of
       the disc is the same shape at the resolutions glass shows. */
    var g = c.createRadialGradient(cx, cy, 0, cx, cy, r);
    g.addColorStop(0, c1);
    g.addColorStop(0.55, c2);
    g.addColorStop(1, hexA(c2, 0));
    c.save(); c.globalAlpha = alpha; c.fillStyle = g;
    c.fillRect(cx - r, cy - r, r * 2, r * 2); c.restore();
  }
  function wordmarkSize(){ return Math.max(64, Math.min(230, window.innerWidth * 0.16)); }
  /* NOTE: the diagonal marker stripes are deliberately NOT painted into
     this scene. They live only inside the demo stage (.gd-pattern), so
     no stripe can ever show through a glass surface or cross chrome. */
  function drawScene(){
    var w = window.innerWidth, h = window.innerHeight;
    sceneW = Math.max(2, Math.round(w * SCALE));
    sceneH = Math.max(2, Math.round(h * SCALE));
    scene.width = sceneW; scene.height = sceneH;
    var c = sctx;
    var dark = document.documentElement.getAttribute('data-theme') === 'dark';
    c.save(); c.scale(SCALE, SCALE);
    if(dark){
      /* Tokyo Night wallpaper: deep blue-black base, accent glows */
      c.fillStyle = '#1a1b26'; c.fillRect(0, 0, w, h);
      wash(c, w * 0.15, 0, 450, 300, 'rgba(122,162,247,0.20)');
      wash(c, w * 0.90, h * 0.20, 400, 300, 'rgba(187,154,247,0.15)');
      wash(c, w * 0.60, h, 350, 250, 'rgba(125,207,255,0.10)');
    } else {
      c.fillStyle = '#F1F6FC'; c.fillRect(0, 0, w, h);
      wash(c, w * 0.15, 0, 450, 300, 'rgba(212,228,248,0.9)');
      wash(c, w * 0.90, h * 0.20, 400, 300, 'rgba(131,181,235,0.28)');
      wash(c, w * 0.60, h, 350, 250, 'rgba(255,214,170,0.18)');
    }
    /* wordmark: same geometry as .ambient .wordmark (right:0, top:56%,
       800 weight, -0.02em tracking, 1.5px stroke, transparent fill) */
    var fs = wordmarkSize();
    c.font = '800 ' + fs + 'px -apple-system,BlinkMacSystemFont,"SF Pro Text","Segoe UI",system-ui,Roboto,"Helvetica Neue",Arial,sans-serif';
    try { c.letterSpacing = (-0.02 * fs) + 'px'; } catch (e) {}
    var tw = c.measureText('FALCON').width;
    c.textBaseline = 'top';
    c.lineWidth = 1.5; c.strokeStyle = dark ? 'rgba(122,162,247,0.16)' : 'rgba(43,98,147,0.13)';
    c.strokeText('FALCON', w - tw, h * 0.56);
    /* blobs sit above the wordmark in the DOM, so they paint last here */
    if(dark){
      blob(c, 140, 120, 280, '#7aa2f7', '#2a3a6e', 0.58);
      blob(c, w - 130, h * 0.20 + 230, 250, '#bb9af7', '#33254f', 0.52);
      blob(c, w * 0.40 + 190, h - 10, 210, '#ff9e64', '#4a2c14', 0.48);
      blob(c, w * 0.26 + 150, h * 0.34 + 150, 170, '#7dcfff', '#17456b', 0.52);
      blob(c, w * 0.78 - 130, h - 40, 150, '#9ece6a', '#2c4420', 0.44);
      blob(c, w * 0.58 + 140, 60, 140, '#f7768e', '#4a1f2b', 0.42);
      /* flowing sheets (matches the CSS ::before/::after curves):
         a blue sheet sweeping up from the bottom-left and a dark fold
         from the top-right, joined by one bright fold edge - these
         long curve edges are what visibly bend at dark glass rims */
      c.beginPath();
      c.moveTo(0, h); c.bezierCurveTo(w * 0.28, h * 0.52, w * 0.52, h * 1.04, w, h * 0.58); c.lineTo(w, h); c.closePath();
      var sg = c.createLinearGradient(0, h * 0.5, 0, h);
      sg.addColorStop(0, 'rgba(122,162,247,0.30)'); sg.addColorStop(1, 'rgba(58,84,150,0.42)');
      c.fillStyle = sg; c.fill();
      c.beginPath();
      c.moveTo(0, h); c.bezierCurveTo(w * 0.28, h * 0.52, w * 0.52, h * 1.04, w, h * 0.58);
      c.strokeStyle = 'rgba(205,222,255,0.50)'; c.lineWidth = 2; c.stroke();
      c.beginPath();
      c.moveTo(w * 0.42, 0); c.bezierCurveTo(w * 0.62, h * 0.30, w * 0.86, h * 0.10, w, h * 0.34); c.lineTo(w, 0); c.closePath();
      c.fillStyle = 'rgba(10,12,24,0.45)'; c.fill();
    } else {
      blob(c, 140, 120, 280, '#ff3d9a', '#ff8ac2', 0.82);
      blob(c, w - 130, h * 0.20 + 230, 250, '#6d4dff', '#a78bff', 0.78);
      blob(c, w * 0.40 + 190, h - 10, 210, '#ff7a1a', '#ffb35c', 0.75);
      blob(c, w * 0.26 + 150, h * 0.34 + 150, 170, '#00b8d9', '#5ee0ff', 0.72);
      blob(c, w * 0.78 - 130, h - 40, 150, '#ff4d6d', '#ff9eb0', 0.70);
      blob(c, w * 0.58 + 140, 60, 140, '#7c3aed', '#c4b5fd', 0.62);
    }
    c.restore();
    /* dot grid: DOM dots are 1.3px dots centred in 22px tiles, so centres
       sit at 11 + 22k CSS px. Paint them in scene-pixel space so the grid
       stays exactly in phase with the real wallpaper. The alpha must match
       the DOM .ambient .dots rule (0.45 light, 0.26 dark): the canvas clone
       and the real wallpaper have to agree, or the grid jumps at every
       glass rim. The alpha is also what caps the rim bend: a dot can only
       swing as far as its own contrast (sidebar rim max 69). */
    var tile = Math.max(2, Math.round(22 * SCALE));
    var dot = document.createElement('canvas');
    dot.width = tile; dot.height = tile;
    var dt = dot.getContext('2d');
    dt.fillStyle = dark ? 'rgba(192,202,245,0.26)' : 'rgba(43,98,147,0.45)';
    dt.beginPath(); dt.arc(tile / 2, tile / 2, Math.max(0.8, 1.3 * SCALE), 0, 6.2832); dt.fill();
    c.fillStyle = c.createPattern(dot, 'repeat');
    c.fillRect(0, 0, sceneW, sceneH);
    sceneData = sctx.getImageData(0, 0, sceneW, sceneH).data;
    sceneVersion++;
    sceneDirty = false;
  }

  /* ---- per-surface displaced render ---- */
  var hosts = [];
  function build(host){
    if(host.querySelector('.lg-clone')) return;
    var w = document.createElement('span'); w.className = 'lg-clone'; w.setAttribute('aria-hidden', 'true');
    var cv = document.createElement('canvas'); cv.className = 'lg-canvas'; cv.setAttribute('aria-hidden', 'true');
    var t = document.createElement('span'); t.className = 'lg-tint';
    w.appendChild(cv); w.appendChild(t);
    host.insertBefore(w, host.firstChild);
    host._lgCanvas = cv;
    host._lgKey = '';
    host._lgScene = -1;
    host._lgRound = host.classList.contains('icon-btn') || host.classList.contains('send-btn') || (host.classList.contains('glass-pill-btn') && host.classList.contains('icon-only'));
    hosts.push(host);
  }
  function renderSurface(host){
    var cv = host._lgCanvas; if(!cv || !sceneData) return; if(currentCanvasOpacity <= 0.01) return;
    var r = host.getBoundingClientRect();
    if(r.width < 2 || r.height < 2){ host._lgKey = ''; return; }
    if(r.bottom < -40 || r.top > window.innerHeight + 40 || r.right < -40 || r.left > window.innerWidth + 40){ host._lgKey = ''; return; }
    var key = r.left.toFixed(1) + ',' + r.top.toFixed(1) + ',' + r.width.toFixed(1) + ',' + r.height.toFixed(1);
    if(host._lgKey === key && host._lgScene === sceneVersion) return;
    host._lgKey = key; host._lgScene = sceneVersion;
    var cw = Math.max(2, Math.round(r.width * SCALE));
    var ch = Math.max(2, Math.round(r.height * SCALE));
    if(cv.width !== cw) cv.width = cw;
    if(cv.height !== ch) cv.height = ch;
    var ctx = cv.getContext('2d');
    if(!host._lgImg || host._lgImg.width !== cw || host._lgImg.height !== ch) host._lgImg = ctx.createImageData(cw, ch);
    var img = host._lgImg, out = img.data, src = sceneData, sw = sceneW, sh = sceneH;
    var ox = r.left * SCALE, oy = r.top * SCALE;
    var band = BAND * SCALE, amp = (lgEnabled ? currentAmp : 0) * SCALE;
    var W = r.width, H = r.height;
    /* circular lenses: small round hosts sample the scene through a
       radial magnification (up to 1.85x at full Liquid, fading with
       the slider amplitude) instead of the rectangular rim band, so
       the wallpaper is genuinely BIGGER inside the circle */
    var isRound = host._lgRound && W <= 56 && Math.abs(W - H) <= 4;
    var magInv = isRound ? 1 / (1 + (lgEnabled ? (currentAmp / 22) * 0.55 : 0)) : 1;
    var ccx = W / 2, ccy = H / 2;
    var swLim = sw - 1.001, shLim = sh - 1.001;
    for(var y = 0; y < ch; y++){
      var cy = y / SCALE;
      var wT = cy < BAND ? (1 - cy / BAND) : 0; wT *= wT * wT;
      var wB = (H - cy) < BAND ? (1 - (H - cy) / BAND) : 0; wB *= wB * wB;
      /* displacement points OUTWARD from the surface: near the rim the
         glass shows wallpaper from just beyond its edge, so background
         features appear pulled in and magnified at the rim, and the
         centre (past the band) samples 1:1. */
      var sy = isRound ? oy + (ccy + (cy - ccy) * magInv) * SCALE : oy + y + (wB - wT) * amp;
      if(sy < 0) sy = 0; else if(sy > shLim) sy = shLim;
      var yi = sy | 0, fy = sy - yi;
      var iRow0 = yi * sw * 4, iRow1 = iRow0 + sw * 4;
      var oRow = y * cw * 4;
      for(var x = 0; x < cw; x++){
        var cx = x / SCALE;
        var wL = cx < BAND ? (1 - cx / BAND) : 0; wL *= wL * wL;
        var wR = (W - cx) < BAND ? (1 - (W - cx) / BAND) : 0; wR *= wR * wR;
        var sx = isRound ? ox + (ccx + (cx - ccx) * magInv) * SCALE : ox + x + (wR - wL) * amp;
        if(sx < 0) sx = 0; else if(sx > swLim) sx = swLim;
        var xi = sx | 0, fx = sx - xi;
        var i00 = iRow0 + xi * 4, i10 = i00 + 4, i01 = iRow1 + xi * 4, i11 = i01 + 4;
        var w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
        var o = oRow + x * 4;
        out[o]     = src[i00]     * w00 + src[i10]     * w10 + src[i01]     * w01 + src[i11]     * w11;
        out[o + 1] = src[i00 + 1] * w00 + src[i10 + 1] * w10 + src[i01 + 1] * w01 + src[i11 + 1] * w11;
        out[o + 2] = src[i00 + 2] * w00 + src[i10 + 2] * w10 + src[i01 + 2] * w01 + src[i11 + 2] * w11;
        out[o + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }
  function renderAll(){
    if(currentCanvasOpacity <= 0.01 && currentAmp <= 0.05) return; /* pure blurry/minimal: canvas pass off */
    if(sceneDirty) drawScene();
    for(var i = 0; i < hosts.length; i++) renderSurface(hosts[i]);
  }
  document.querySelectorAll('.glass,.glass-sm,.card,.sidebar,.topbar,.rail,.modal-card,.drawer,.composer,.toast,.input,.icon-btn,.pill-model,.model-pill,.btn:not(.ghost):not(.danger-solid),.send-btn,.nav-glide,.rail-glide,.seg,.seg-lens,.glass-select-trigger,.glass-menu,.glass-input,.glass-pill-btn').forEach(build);
  renderAll();
  var queued = false;
  function schedule(){
    if(queued) return; queued = true;
    requestAnimationFrame(function(){ queued = false; renderAll(); });
  }
  window.addEventListener('resize', function(){ sceneDirty = true; schedule(); });
  /* Scroll fast path: a scroll does not change any host's position
     relative to the content it sits in, so the canvases stay correct
     while scrolling (they move with their hosts). Repaint once, 140 ms
     after the last scroll event, instead of re-rendering every visible
     surface per scroll event. Fixed hosts (sidebar, topbar) do not move
     on scroll, so their key check already skips them. Other scrollers
     (sidebar nav, menus) still repaint on the next frame. */
  var scrollTimer = null;
  document.addEventListener('scroll', function(e){
    var t = e.target;
    var inPages = !!(t && t.closest && t.closest('#pages'));
    if(inPages){
      if(scrollTimer) clearTimeout(scrollTimer);
      scrollTimer = setTimeout(function(){ scrollTimer = null; renderAll(); }, 140);
      return;
    }
    schedule();
  }, true);
  document.addEventListener('click', function(){ setTimeout(schedule, 80); }, true);
  document.getElementById('collapseBtn').addEventListener('transitionend', schedule);
  var toastsBox = document.getElementById('toasts');
  if(toastsBox && window.MutationObserver){
    new MutationObserver(function(muts){
      muts.forEach(function(m){
        m.addedNodes.forEach(function(n){
          if(n.nodeType === 1 && n.classList && n.classList.contains('toast')){ build(n); renderSurface(n); }
        });
      });
    }).observe(toastsBox, { childList: true });
  }
  if(window.MutationObserver){
    var mo = new MutationObserver(schedule);
    document.querySelectorAll('.backdrop,.drawer-wrap').forEach(function(el){
      mo.observe(el, { attributes: true, attributeFilter: ['class'] });
    });
  }
  /* ---- refraction on/off toggle + pixel-diff proof ----
     window.__lg.setEnabled(false) re-renders every surface with zero
     displacement (plain wallpaper clone); measure() renders the sidebar
     canvas both ways and diffs it pixel by pixel - rim band vs centre -
     and writes the numbers into the Liquid Glass demo strip (#lgStats),
     so the effect is provable with numbers, not just by eye. */
  function tr(key, params){
    return window.FalconI18n ? window.FalconI18n.t(key, params) : key;
  }
  function paintToggle(){
    var b = document.getElementById('lgToggleBtn');
    if(b) b.textContent = tr(lgEnabled ? 'demo.refractionOn' : 'demo.refractionOff');
  }
  function forceRender(host){
    if(host){ host._lgKey = ''; renderSurface(host); return; }
    for(var i = 0; i < hosts.length; i++) hosts[i]._lgKey = '';
    renderAll();
  }
  function setEnabled(on){
    lgEnabled = !!on;
    forceRender();
    paintToggle();
  }
  function measure(){
    if(currentAmp < 0.05){
      var offEl = document.getElementById('lgStats');
      if(offEl) offEl.textContent = tr('demo.pixelTestOff', { value: currentGlassValue,
        amp: currentAmp.toFixed(1), canvas: Math.round(currentCanvasOpacity*100) });
      return { rimMean: 0, rimMax: 0, centreMean: 0, centreMax: 0, amp: currentAmp, band: BAND, value: currentGlassValue };
    }
    var host = document.querySelector('.sidebar');
    if(!host || !host._lgCanvas || !sceneData) return null;
    var was = lgEnabled;
    lgEnabled = true; forceRender(host);
    var cv = host._lgCanvas, ctx = cv.getContext('2d');
    var onData = ctx.getImageData(0, 0, cv.width, cv.height).data;
    lgEnabled = false; forceRender(host);
    var offData = ctx.getImageData(0, 0, cv.width, cv.height).data;
    lgEnabled = was; forceRender(host);
    var bandPx = BAND * SCALE;
    var rimSum = 0, rimMax = 0, rimN = 0, cSum = 0, cMax = 0, cN = 0;
    for(var y = 0; y < cv.height; y++){
      for(var x = 0; x < cv.width; x++){
        var i = (y * cv.width + x) * 4;
        var d = (Math.abs(onData[i] - offData[i]) + Math.abs(onData[i + 1] - offData[i + 1]) + Math.abs(onData[i + 2] - offData[i + 2])) / 3;
        var edge = Math.min(x, y, cv.width - 1 - x, cv.height - 1 - y);
        if(edge < bandPx){ rimSum += d; if(d > rimMax) rimMax = d; rimN++; }
        else { cSum += d; if(d > cMax) cMax = d; cN++; }
      }
    }
    var res = { rimMean: rimN ? rimSum / rimN : 0, rimMax: rimMax,
                centreMean: cN ? cSum / cN : 0, centreMax: cMax, amp: currentAmp, band: BAND, value: currentGlassValue };
    var el = document.getElementById('lgStats');
    if(el){
      el.textContent = tr('demo.pixelTestResult', { rimMean: res.rimMean.toFixed(1),
        rimMax: res.rimMax.toFixed(0), centreMean: res.centreMean.toFixed(1),
        centreMax: res.centreMax.toFixed(0), amp: currentAmp.toFixed(1),
        band: BAND, value: currentGlassValue });
    }
    return res;
  }
  var tglBtn = document.getElementById('lgToggleBtn');
  if(tglBtn) tglBtn.addEventListener('click', function(){ setEnabled(!lgEnabled); });
  var msrBtn = document.getElementById('lgMeasureBtn');
  if(msrBtn) msrBtn.addEventListener('click', function(){ measure(); });
  /* Glass modes (Settings slider): liquid renders the canvas pass;
     blurry and minimal never render it (CSS hides the canvases and
     supplies frost or solid surfaces instead). repaint() re-paints the
     scene after a theme switch so the refraction follows the palette. */
  function setGlassMode(m){ setGlassParams({value: m==='blurry'?50:m==='minimal'?100:0, amp: m==='liquid'?34:0, canvasOpacity: m==='liquid'?1:0}); }
  var glassRepaintTimer = null;
  function setGlassParams(pr){
    if(!pr) return;
    if(typeof pr.value === 'number') currentGlassValue = pr.value;
    if(typeof pr.amp === 'number') currentAmp = pr.amp;
    if(typeof pr.canvasOpacity === 'number') currentCanvasOpacity = pr.canvasOpacity;
    glassMode = currentGlassValue < 50 ? 'liquid' : 'blurry';
    lgEnabled = currentAmp > 0.05;
    // force re-render with new amp/opacity
    for(var i=0;i<hosts.length;i++) hosts[i]._lgKey='';
    /* Repaint on a short debounce, not inline: the glass slider streams
       a value per animation frame, and a full per-pixel repaint blocks
       painting for ~0.5 s, which used to swallow the whole interpolation
       (value and lens only appeared after the animation was over). The
       CSS vars (blur, tint, opacity) still move every frame, so the
       finish changes smoothly live; the pixel refraction follows 120 ms
       after the last change. */
    if(currentCanvasOpacity > 0.01){
      if(glassRepaintTimer) clearTimeout(glassRepaintTimer);
      glassRepaintTimer = setTimeout(function(){ glassRepaintTimer = null; renderAll(); }, 120);
    }
    paintToggle();
    if(DEBUG_GLASS) setTimeout(measure, 80);
  }
  function repaint(){ sceneDirty = true; forceRender(); }
  /* debug + proof hook: window.__lg = { renderAll, hosts, setEnabled,
     toggle, isEnabled, measure, setGlassMode, getGlassMode, repaint } */
  window.__lg = { renderAll: renderAll, hosts: hosts, sceneVersion: function(){ return sceneVersion; },
    setEnabled: setEnabled, toggle: function(){ setEnabled(!lgEnabled); },
    isEnabled: function(){ return lgEnabled; }, measure: measure,
    setGlassMode: setGlassMode, setGlassParams: setGlassParams, getGlassParams: function(){ return {value: currentGlassValue, amp: currentAmp, canvasOpacity: currentCanvasOpacity}; },
    getGlassMode: function(){ return glassMode; }, repaint: repaint };
  (function(){ var initV = parseFloat(document.documentElement.getAttribute('data-glass-value')); if(!isNaN(initV)){ var t = initV<=50 ? initV/50 : 1; currentGlassValue = initV; currentAmp = initV<=50 ? 34*(1-initV/50) : 0; currentCanvasOpacity = initV<=50 ? 1-initV/50 : 0; lgEnabled = currentAmp>0.05; } if(currentAmp<0.05){ paintToggle(); } })();
  if(window.FalconI18n) window.FalconI18n.onChange(paintToggle);
  if(DEBUG_GLASS) setTimeout(measure, 450);
})();
