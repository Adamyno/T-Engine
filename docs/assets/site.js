(function() {
  // Theme handling
  var saved = null;
  try { saved = localStorage.getItem('tengine-theme'); } catch(e) {}
  if (saved) document.documentElement.setAttribute('data-theme', saved);
  window.toggleTheme = function() {
    var cur = document.documentElement.getAttribute('data-theme') === 'light' ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', cur);
    try { localStorage.setItem('tengine-theme', cur); } catch(e) {}
    updateThemeBtn();
  };
  function updateThemeBtn() {
    var b = document.getElementById('themeBtn');
    if (!b) return;
    var isLight = document.documentElement.getAttribute('data-theme') === 'light';
    b.textContent = isLight ? '🌙 Dark' : '☀️ Light';
  }
  document.addEventListener('DOMContentLoaded', function() {
    updateThemeBtn();
    // Table row filters by data-model
    document.querySelectorAll('.filter-bar button').forEach(function(btn) {
      btn.addEventListener('click', function() {
        var f = btn.getAttribute('data-filter');
        document.querySelectorAll('.filter-bar button').forEach(function(x) { x.classList.remove('active'); });
        btn.classList.add('active');
        document.querySelectorAll('tr[data-model]').forEach(function(tr) {
          tr.style.display = (f === 'all' || tr.getAttribute('data-model') === f) ? '' : 'none';
        });
      });
    });
    // Copy buttons on pre blocks
    document.querySelectorAll('pre').forEach(function(pre) {
      var btn = document.createElement('button');
      btn.textContent = 'Copy';
      btn.style.cssText = 'position:absolute;top:8px;right:10px;font-size:11px;padding:3px 9px;border-radius:6px;border:1px solid #334155;background:#1e293b;color:#cbd5e1;cursor:pointer;';
      btn.addEventListener('click', function() {
        var txt = pre.innerText.replace(/^Copy\n/, '');
        if (navigator.clipboard) navigator.clipboard.writeText(txt).then(function() {
          btn.textContent = 'Copied!'; setTimeout(function(){ btn.textContent = 'Copy'; }, 1600);
        });
      });
      pre.appendChild(btn);
    });
  });
})();
