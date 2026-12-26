"""Open and close the bucket list.

    pip install cryptography
    python bucket-list/lock.py open     # writes list.txt, which git ignores
    python bucket-list/lock.py close    # locks list.txt back into list.json
    python bucket-list/lock.py add      # lets similar answers open it too
    python bucket-list/lock.py new      # locks list.txt under two new answers

list.json is all that is public. The list in it is encrypted, and either answer
to the question on the page opens it, as does anything added as similar. Never commit list.txt or an answer.

In list.txt a line that starts with # is a heading (a # by itself starts an
untitled part), an empty line leaves a gap, and [x] at the end of a line stamps
it as done.
"""
import base64
import getpass
import hashlib
import json
import os
import random
import re
import sys
import unicodedata
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

HERE = Path(__file__).resolve().parent
BOX = HERE / 'list.json'
LIST = HERE / 'list.txt'
ROUNDS = 600_000
# Words that carry no meaning in an answer. bucket.js has the same list.
FILLER = set('''a an and any anybody anyone at but by everybody everyone for from her
him i idea in is it me my of on one or our people person some somebody someone that the their them they thing this to us we with you your'''.split())


def b64(raw):
    return base64.b64encode(raw).decode()


def plain(answer):
    """The words that matter, without case, punctuation or endings, as in bucket.js."""
    s = re.sub("['\u2019]", '', unicodedata.normalize('NFKC', answer).lower())
    words = ''.join(c if c.isalnum() else ' ' for c in s).split()
    return [re.sub('(ing|ed|s)$', '', re.sub('ies$', 'y', w)) for w in words if w not in FILLER]


def readings(answer):
    """Every run of one to three words, so that a longer answer may contain a known one."""
    words = plain(answer)[:8]
    runs = [' '.join(words[i:i + n]) for n in (1, 2, 3) for i in range(len(words) - n + 1)]
    return list(dict.fromkeys(runs))


def stretch(words, salt, rounds):
    return hashlib.pbkdf2_hmac('sha256', words.encode(), salt, rounds, 32)


def seal(key, raw):
    iv = os.urandom(12)
    return {'iv': b64(iv), 'data': b64(AESGCM(key).encrypt(iv, raw, None))}


def unseal(key, part):
    return AESGCM(key).decrypt(base64.b64decode(part['iv']), base64.b64decode(part['data']), None)


def unlock(box, answer):
    """The key to the list, which is stored once under each answer."""
    for words in readings(answer):
        own = stretch(words, base64.b64decode(box['salt']), box['rounds'])
        for lock in box['locks']:
            try:
                return unseal(own, lock)
            except InvalidTag:
                pass
    sys.exit('That answer does not open the list.')


def pack(text, answers):
    return json.dumps({'answers': answers, 'list': text.strip()}, ensure_ascii=False).encode()


def add(box, key, answers):
    """One more lock for each answer, shuffled so that their order says nothing."""
    salt = base64.b64decode(box['salt'])
    for words in dict.fromkeys(' '.join(plain(a)) for a in answers):
        if not 1 <= len(words.split()) <= 3:
            sys.exit(f'Use one to three words that matter, not "{words}".')
        box['locks'].append(seal(stretch(words, salt, box['rounds']), key))
    random.SystemRandom().shuffle(box['locks'])


def new(text, answers):
    key = os.urandom(32)
    box = {'rounds': ROUNDS, 'salt': b64(os.urandom(16)), 'locks': [], 'list': seal(key, pack(text, answers))}
    add(box, key, answers)
    return box


def main():
    what = sys.argv[1] if len(sys.argv) == 2 else ''
    if what == 'new':
        answers = [getpass.getpass('First answer: '), getpass.getpass('Second answer, after "the idea of": ')]
        box = new(LIST.read_text('utf-8'), answers)
    elif what in ('open', 'close', 'add'):
        box = json.loads(BOX.read_text())
        key = unlock(box, getpass.getpass('Either answer: '))
        inside = json.loads(unseal(key, box['list']))
        if what == 'open':
            LIST.write_text(inside['list'] + '\n', 'utf-8')
            return print('Edit', LIST, 'and then run: python bucket-list/lock.py close')
        if what == 'add':
            add(box, key, getpass.getpass('Similar answers, separated by commas: ').split(','))
        else:
            box['list'] = seal(key, pack(LIST.read_text('utf-8'), inside['answers']))
    else:
        sys.exit(__doc__)
    BOX.write_text(json.dumps(box, indent=1) + '\n')
    print('Locked. Commit', BOX.name)


if __name__ == '__main__':
    main()
