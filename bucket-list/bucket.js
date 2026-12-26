/**
 * The list is encrypted in list.json. An answer is stretched into a key, and
 * a wrong one simply does not open it: neither answer is written down here.
 */
const form = document.getElementById('lock');
const field = document.getElementById('answer');
const button = form.querySelector('button');
const said = document.getElementById('said');
const page = document.getElementById('list');
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;

const box = fetch('list.json').then((r) => (r.ok ? r.json() : Promise.reject(new Error(r.status))));
box.catch(() => {});

const bytes = (b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
const unseal = async (key, { iv, data }) => crypto.subtle.decrypt({ name: 'AES-GCM', iv: bytes(iv) }, key, bytes(data));

// Words that carry no meaning in an answer. lock.py has the same list.
const FILLER = new Set(`a an and any anybody anyone at but by everybody everyone for from her
him i idea in is it me my of on one or our people person some somebody someone that the their them they thing this to us we with you your`.split(/\s+/));

// The words that matter, without case, punctuation or endings.
const plain = (answer) => answer.normalize('NFKC').toLowerCase().replace(/['\u2019]/g, '')
  .split(/[^\p{L}\p{N}]+/u).filter((w) => w && !FILLER.has(w))
  .map((w) => w.replace(/ies$/, 'y').replace(/(ing|ed|s)$/, ''));

// Every run of one to three words, so that a longer answer may contain a known one.
function readings(answer) {
  const words = plain(answer).slice(0, 8);
  return [...new Set([1, 2, 3].flatMap((n) => words.slice(n - 1).map((_, i) => words.slice(i, i + n).join(' '))))];
}

async function tryWords(words) {
  const { rounds, salt, locks, list } = await box;
  const secret = await crypto.subtle.importKey('raw', new TextEncoder().encode(words), 'PBKDF2', false, ['deriveKey']);
  const own = await crypto.subtle.deriveKey({ name: 'PBKDF2', hash: 'SHA-256', salt: bytes(salt), iterations: rounds },
    secret, { name: 'AES-GCM', length: 256 }, false, ['decrypt']);
  for (const lock of locks) {
    const raw = await unseal(own, lock).catch(() => null);
    if (!raw) continue;
    const key = await crypto.subtle.importKey('raw', raw, 'AES-GCM', false, ['decrypt']);
    return JSON.parse(new TextDecoder().decode(await unseal(key, list)));
  }
  return null;
}

const unlock = async (answer) => (await Promise.all(readings(answer).map(tryWords))).find(Boolean);

const make = (tag, text = '', name = '') => Object.assign(document.createElement(tag), { textContent: text, className: name });

function write(text) {
  let part = page.appendChild(make('div', '', 'notes'));
  let group = null;
  for (const line of text.split('\n').map((l) => l.trim())) {
    if (line.startsWith('#')) {
      const row = page.appendChild(make('section', '', 'part'));
      const title = line.slice(1).trim();
      if (title) row.append(make('h3', title));
      else row.classList.add('last');
      part = row.appendChild(make('div', '', 'items'));
      group = null;
    } else if (!line) {
      group = null;
    } else if (part.className === 'notes') {
      part.append(make('p', line));
    } else {
      group ??= part.appendChild(make('ul'));
      const item = group.appendChild(make('li', line.replace(/\s*\[x\]$/i, '')));
      if (/\p{Script=Han}/u.test(line)) item.lang = 'zh-Hans';
      if (/\[x\]$/i.test(line)) {
        item.append(Object.assign(make('img', '', 'done'), { src: '../assets/favicon.png', alt: ' (done)', width: 64, height: 64 }));
      }
    }
  }
  const back = page.appendChild(make('p', '', 'back'));
  back.append(Object.assign(make('a', 'Back to my front page'), { href: '../' }));
}

function open({ answers: [first, second], list }) {
  const [one, ...six] = document.querySelectorAll('.blank');
  [[one, first], ...six.map((blank, i) => [blank, second.split(' ')[i] ?? ''])].forEach(([blank, word], i) => {
    const b = blank.appendChild(make('b', word));
    b.style.setProperty('--i', i);
  });
  write(list);
  page.hidden = false;
  document.body.classList.add('open');
  said.textContent = 'That’s one of them.';
  // Let the boat come in before moving on to the list.
  setTimeout(() => {
    page.focus({ preventScroll: true });
    page.scrollIntoView({ behavior: calm ? 'auto' : 'smooth' });
  }, calm ? 0 : 3000);
}

let misses = 0;
form.addEventListener('submit', async (event) => {
  event.preventDefault();
  button.disabled = true;
  document.body.classList.add('asked');
  said.textContent = '';
  try {
    const inside = await unlock(field.value);
    if (inside) return open(inside);
    misses += 1;
    document.getElementById('skiff').style.setProperty('--away', Math.min(misses, 6));
    said.textContent = 'That isn’t one of them. Try again.';
    field.select();
  } catch {
    said.textContent = 'The list couldn’t be loaded. Check your connection and reload the page.';
  } finally {
    button.disabled = false;
  }
});
