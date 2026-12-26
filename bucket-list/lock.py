"""Open and close the bucket list.

    pip install cryptography
    python bucket-list/lock.py open     # writes list.txt, which git ignores
    python bucket-list/lock.py close    # locks list.txt back into list.json
    python bucket-list/lock.py new      # locks list.txt under two new answers

list.json is all that is public. The list in it is encrypted, and either answer
to the question on the page opens it. Never commit list.txt or an answer.

In list.txt a line that starts with # is a heading (a # by itself starts an
untitled part), an empty line leaves a gap, and [x] at the end of a line stamps
it as done.
"""
import base64
import getpass
import hashlib
import json
import os
import sys
import unicodedata
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

HERE = Path(__file__).resolve().parent
BOX = HERE / 'list.json'
LIST = HERE / 'list.txt'
ROUNDS = 600_000


def b64(raw):
    return base64.b64encode(raw).decode()


def plain(answer):
    """Forgive case, punctuation, plurals and a leading "the idea of", as bucket.js does."""
    s = unicodedata.normalize('NFKC', answer).lower()
    words = ''.join(c for c in s if c.isalnum() or c.isspace()).split()
    if words[:3] == ['the', 'idea', 'of']:
        words = words[3:]
    return ' '.join(w[:-1] if w.endswith('s') else w for w in words)


def stretch(answer, salt, rounds):
    return hashlib.pbkdf2_hmac('sha256', plain(answer).encode(), salt, rounds, 32)


def seal(key, raw):
    iv = os.urandom(12)
    return {'iv': b64(iv), 'data': b64(AESGCM(key).encrypt(iv, raw, None))}


def unseal(key, part):
    return AESGCM(key).decrypt(base64.b64decode(part['iv']), base64.b64decode(part['data']), None)


def unlock(box, answer):
    """The key to the list, which is stored once under each answer."""
    own = stretch(answer, base64.b64decode(box['salt']), box['rounds'])
    for lock in box['locks']:
        try:
            return unseal(own, lock)
        except InvalidTag:
            pass
    sys.exit('That answer does not open the list.')


def pack(text, answers):
    return json.dumps({'answers': answers, 'list': text.strip()}, ensure_ascii=False).encode()


def new(text, answers):
    key, salt = os.urandom(32), os.urandom(16)
    return {'rounds': ROUNDS, 'salt': b64(salt), 'locks': [seal(stretch(a, salt, ROUNDS), key) for a in answers],
            'list': seal(key, pack(text, answers))}


def main():
    what = sys.argv[1] if len(sys.argv) == 2 else ''
    if what == 'new':
        answers = [getpass.getpass('First answer: '), getpass.getpass('Second answer, after "the idea of": ')]
        box = new(LIST.read_text('utf-8'), answers)
    elif what in ('open', 'close'):
        box = json.loads(BOX.read_text())
        key = unlock(box, getpass.getpass('Either answer: '))
        inside = json.loads(unseal(key, box['list']))
        if what == 'open':
            LIST.write_text(inside['list'] + '\n', 'utf-8')
            return print('Edit', LIST, 'and then run: python bucket-list/lock.py close')
        box['list'] = seal(key, pack(LIST.read_text('utf-8'), inside['answers']))
    else:
        sys.exit(__doc__)
    BOX.write_text(json.dumps(box, indent=1) + '\n')
    print('Locked. Commit', BOX.name)


if __name__ == '__main__':
    main()
