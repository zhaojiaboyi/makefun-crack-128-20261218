"""Crack 128 Big Numbers: factor up to 128 integers below 2^62 into primes, fast.

Strategy, tuned for the test mix (mostly primes, smooth numbers, small-times-large
products, and only a handful of hard semiprimes per test):

1. One gcd against the primorial of the primes below 1000 strips every small factor
   in C-speed bigint arithmetic; the few primes that actually divide are then divided
   out with their multiplicities. Numbers that are pure small-factor products (the
   smooth test) finish here without any Python-level trial division loop.
2. A deterministic Miller-Rabin test for < 2^64 (the known seven-base set) recognises
   the many large primes and rejects strong pseudoprimes to small base sets, which
   these tests deliberately include.
3. Perfect squares are split with isqrt (prime squares are a named test kind).
4. What is left is genuinely composite with large factors: Pollard's rho with Brent's
   cycle search, a gcd batched every 128 steps, deterministic polynomial sequence so
   both graded runs write identical bytes.

Reads the single /input/<id>.in file, writes /output/<id>.out. With no /input
directory (local sample check) it reads stdin and writes stdout instead.
"""

import os
import sys
from math import gcd, isqrt

# Primes below 1000, sieved once at import (168 primes; the sieve is microseconds).
def _primes_below(limit):
    sieve = bytearray(b"\x01") * limit
    sieve[0:2] = b"\x00\x00"
    for i in range(2, isqrt(limit) + 1):
        if sieve[i]:
            sieve[i * i :: i] = b"\x00" * len(sieve[i * i :: i])
    return [i for i in range(limit) if sieve[i]]

_SMALL = _primes_below(1000)
_PRIMORIAL = 1
for _p in _SMALL:
    _PRIMORIAL *= _p

# Deterministic Miller-Rabin bases for every n < 2^64.
_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def is_prime(n):
    """Exact primality for n < 2^64."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in _BASES:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _rho(n):
    """A nontrivial factor of composite n via Brent's Pollard rho."""
    if n % 2 == 0:
        return 2
    if n % 3 == 0:
        return 3
    c = 1
    while True:
        y = 2
        r = 1
        q = 1
        g = 1
        m = 128
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % n
                    q = (q * (x - y)) % n
                g = gcd(q, n)
                k += m
            r <<= 1
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if g != n:
            return g
        c += 1  # unlucky polynomial: next deterministic one


def _split(n, out):
    """Append the prime factors of n (no factor below 1000) to out, unsorted."""
    if n == 1:
        return
    if is_prime(n):
        out.append(n)
        return
    root = isqrt(n)
    if root * root == n:
        _split(root, out)
        _split(root, out)
        return
    # Prime cubes are also a named kind; a float cube root plus a ±2 correction
    # settles them without a rho walk. n < 2^62 keeps the float estimate close.
    cube = round(n ** (1.0 / 3.0))
    for cand in (cube - 2, cube - 1, cube, cube + 1, cube + 2):
        if cand > 1 and cand * cand * cand == n:
            _split(cand, out)
            _split(cand, out)
            _split(cand, out)
            return
    d = _rho(n)
    _split(d, out)
    _split(n // d, out)


def factor(n):
    """All prime factors of n in non-decreasing order, with multiplicity."""
    out = []
    g = gcd(n, _PRIMORIAL)
    if g > 1:
        for p in _SMALL:
            if p * p > g and g == 1:
                break
            while n % p == 0:
                out.append(p)
                n //= p
            if g % p == 0:
                while g % p == 0:
                    g //= p
                if g == 1:
                    break
    if n > 1:
        _split(n, out)
    out.sort()
    return out


def solve(data):
    nums = data.split()
    if not nums:
        return ""
    count = int(nums[0])
    cache = {}
    lines = []
    for token in nums[1 : 1 + count]:
        n = int(token)
        line = cache.get(n)
        if line is None:
            line = " ".join(map(str, factor(n)))
            cache[n] = line
        lines.append(line)
    return "\n".join(lines) + "\n"


def main():
    in_dir = "/input"
    if os.path.isdir(in_dir):
        names = [name for name in os.listdir(in_dir) if name.endswith(".in")]
        if names:
            name = names[0]
            with open(os.path.join(in_dir, name), "rb") as fh:
                data = fh.read()
            os.makedirs("/output", exist_ok=True)
            out_name = name[:-3] + ".out"
            with open(os.path.join("/output", out_name), "w") as fh:
                fh.write(solve(data))
            return
    sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
