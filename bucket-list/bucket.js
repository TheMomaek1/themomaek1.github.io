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

// Case, punctuation, plurals and a leading "the idea of" are forgiven. lock.py does the same.
function plain(answer) {
  const words = answer.normalize('NFKC').toLowerCase().replace(/[^\p{L}\p{N}\s]/gu, '').split(/\s+/).filter(Boolean);
  if (words.slice(0, 3).join(' ') === 'the idea of') words.splice(0, 3);
  return words.map((w) => w.replace(/s$/, '')).join(' ');
}

async function unlock(answer) {
  const { rounds, salt, locks, list } = await box;
  const secret = await crypto.subtle.importKey('raw', new TextEncoder().encode(plain(answer)), 'PBKDF2', false, ['deriveKey']);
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
  said.textContent = '';
  try {
    // Someone who knows both may well write both.
    for (const answer of new Set([field.value, ...field.value.split(/,|\band\b/i)])) {
      const inside = plain(answer) && await unlock(answer);
      if (inside) return open(inside);
    }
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
