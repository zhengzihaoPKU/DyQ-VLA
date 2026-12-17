const dialog = document.getElementById('figure-dialog');
const fullImage = document.getElementById('figure-full');
const figureCaption = document.getElementById('figure-caption');
if (dialog && typeof dialog.showModal === 'function') {
  document.querySelectorAll('.paper-figure a').forEach(link => {
    link.addEventListener('click', event => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      const original = link.querySelector('img');
      document.querySelector('.figure-viewport').classList.remove('is-zoomed');
      document.querySelector('#figure-zoom .button-label').textContent = 'Actual size';
      document.getElementById('figure-zoom').setAttribute('aria-pressed', 'false');
      fullImage.src = link.href;
      fullImage.alt = original.alt;
      const figure = link.closest('figure');
      const source = figure.dataset.paperSource;
      figureCaption.textContent = (source ? source + ' · ' : '') + figure.querySelector('figcaption').textContent;
      dialog.showModal();
    });
  });
  dialog.querySelector('.close-dialog').addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', event => { if (event.target === dialog) dialog.close(); });
}
const copyButton = document.getElementById('copy-citation');
copyButton.addEventListener('click', async () => {
  const status = document.getElementById('copy-status');
  try {
    await navigator.clipboard.writeText(document.getElementById('bibtex').textContent);
    copyButton.querySelector('.button-label').textContent = 'Copied';
    status.textContent = 'BibTeX copied to clipboard.';
  } catch {
    const range = document.createRange();
    range.selectNodeContents(document.getElementById('bibtex'));
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    status.textContent = 'Citation selected. Press Ctrl+C or ⌘C to copy.';
  }
});

const zoomButton = document.getElementById('figure-zoom');
zoomButton.addEventListener('click', () => {
  const enlarged = document.querySelector('.figure-viewport').classList.toggle('is-zoomed');
  zoomButton.querySelector('.button-label').textContent = enlarged ? 'Fit to screen' : 'Actual size';
  zoomButton.setAttribute('aria-pressed', String(enlarged));
});

// Keep navigation tied to the section currently being read.
const pageSections = [...document.querySelectorAll('main > section[id]')];
const pageLinks = [...document.querySelectorAll('nav a[href^="#"]')];
const progress = document.querySelector('.reading-progress');
let scrollPending = false;
function updateReadingPosition() {
  const position = window.scrollY + 150;
  let current = 'top';
  pageSections.forEach(section => { if (section.offsetTop <= position) current = section.id; });
  pageLinks.forEach(link => {
    if (link.hash === '#' + current) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  });
  const distance = document.documentElement.scrollHeight - window.innerHeight;
  progress.style.transform = `scaleX(${distance > 0 ? Math.min(1, Math.max(0, window.scrollY / distance)) : 0})`;
  scrollPending = false;
}
window.addEventListener('scroll', () => {
  if (!scrollPending) { scrollPending = true; requestAnimationFrame(updateReadingPosition); }
}, {passive: true});
window.addEventListener('resize', updateReadingPosition);
window.addEventListener('load', updateReadingPosition);
updateReadingPosition();
