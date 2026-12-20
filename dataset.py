"""
10,000-Fact (1-to-9 Word) + Multi-Domain Math & Trig Character-Level Dataset.

Tasks:
  1. fact1_mw      : 10,000 multi-word facts (1,250 unique 1-to-9 word subjects x 8 relations)
  2. arith_add_ood : Held-out OOD 2-digit addition with carries (A:29+15=44)
  3. arith_mul_ood : Held-out OOD multiplication (X:14*17=238)
  4. arith_div_ood : Held-out OOD exact integer division (D:156/12=13)
  5. trig_ood      : Held-out OOD trigonometry sin/cos/tan in degrees (T:sin(30)=0.50)
  6. reverse_ood   : Held-out OOD mixed-case + digit reversal (R:qW4CP7=7PC4Wq)

Length-bucketed batching keeps math/trig/reversal batches at T<=20 while 9-word facts
pack cleanly into tight buckets up to MAX_SEQ_LEN=128.
"""

import math
import random
import string
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

from tokenizer import encode, PAD_ID, BOS_ID, EOS_ID, STOI

MAX_SEQ_LEN = 128
N_ENTITIES = 1250
RELATIONS = ["ally", "home", "job", "pet", "tool", "food", "gem", "song"]  # 1,250 x 8 = 10,000 facts!

_W1 = [
    "Sol", "Vega", "Atlas", "Nova", "Orion", "Lyra", "Rigel", "Draco", "Ceres", "Pallas",
    "Vesta", "Juno", "Titan", "Rhea", "Dione", "Tethys", "Mimas", "Io", "Europa", "Callisto",
    "Phobos", "Deimos", "Triton", "Charon", "Eris", "Sedna", "Quaoar", "Haumea", "Orcus", "Argo",
    "Kira", "Zara", "Milo", "Nora", "Theo", "Lina", "Ezra", "Cora", "Owen", "Maya",
]
_ADJ = [
    "Red", "Blue", "Gold", "Dark", "Wild", "Old", "New", "High", "Deep", "Cold",
    "Warm", "Fast", "Tall", "Soft", "Hard", "Pale", "Gray", "Iron", "Pure", "Calm",
    "Bold", "Keen", "Vast", "Dim", "Raw", "Dry", "Wet", "Low", "Far", "Near",
]
_MID = [
    "Oak", "Star", "Stone", "Snow", "Sea", "Sun", "Pine", "Lake", "Rock", "Fire",
    "Ice", "Sand", "Mist", "Wind", "Hill", "Moon", "Rain", "Wood", "Salt", "Clay",
    "Ash", "Dew", "Fog", "Sky", "Mud", "Bay", "Rim", "Fen", "Bog", "Crag",
]
_LINK = ["of", "by", "on", "in", "at", "near", "from", "with"]
_NOUNS = {
    "ally": ["Bay", "Mill", "Peak", "Cave", "Fort", "Hall", "Port", "Tree", "Ship", "Gate", "Fox", "Leaf", "Keep", "Isle"],
    "home": ["Bay", "Lake", "Hill", "Ridge", "Rock", "Cove", "Town", "Peak", "Dune", "Glen", "Mesa", "Port", "Vale", "Dock"],
    "job":  ["Mate", "Smith", "Guard", "Scribe", "Chief", "Keeper", "Maker", "Weaver", "Fixer", "Potter", "Sailor", "Herder"],
    "pet":  ["Hawk", "Wolf", "Boar", "Hare", "Jay", "Toad", "Owl", "Crab", "Frog", "Bear", "Crow", "Lamb", "Gull", "Swan"],
    "tool": ["Key", "Staff", "Bell", "Lamp", "Hook", "Coin", "Pick", "Lens", "Pike", "Knife", "Loop", "Blade", "Pole", "Seal"],
    "food": ["Loaf", "Tea", "Soup", "Stew", "Milk", "Rice", "Tart", "Cake", "Jam", "Bun", "Roll", "Pie", "Curd", "Fig"],
    "gem":  ["Pearl", "Flint", "Dust", "Jet", "Spar", "Mica", "Amber", "Quartz", "Topaz", "Stone", "Ore", "Gem", "Ruby", "Jade"],
    "song": ["Chant", "Drum", "Flute", "Tune", "Lull", "Chime", "Ballad", "March", "Chorus", "Echo", "Verse", "Air", "Hymn", "Ode"],
}


def _gen_phrase(rng: random.Random, n_words: int, nouns: List[str]) -> str:
    """Generate a compact, readable 1-to-9 word English phrase."""
    if n_words == 1:
        return rng.choice(_W1)
    if n_words == 2:
        return f"{rng.choice(_ADJ)} {rng.choice(nouns)}"
    if n_words == 3:
        return f"{rng.choice(_ADJ)} {rng.choice(_MID)} {rng.choice(nouns)}"
    # 4 to 9 words: structured readable phrase like "Old Red Oak Hall of Deep Blue Sea Bay"
    words = [rng.choice(_ADJ), rng.choice(_MID)]
    while len(words) < n_words - 1:
        if len(words) == n_words // 2 and n_words >= 5:
            words.append(rng.choice(_LINK))
        elif len(words) % 2 == 0:
            words.append(rng.choice(_ADJ))
        else:
            words.append(rng.choice(_MID))
    words.append(rng.choice(nouns))
    return " ".join(words)


def _build_unique_phrases(rng: random.Random, nouns: List[str], n: int = N_ENTITIES) -> List[str]:
    """Generate n unique phrases distributed across 1..9 words (up to 52 chars)."""
    seen = set()
    out = []
    # Mix 1-word (30), then evenly distribute 2..9 words (~152 each)
    for w in _W1[:30]:
        if w not in seen:
            seen.add(w)
            out.append(w)
    while len(out) < n:
        nw = rng.randint(2, 9)
        p = _gen_phrase(rng, nw, nouns)
        if len(p) <= 50 and p not in seen:
            seen.add(p)
            out.append(p)
    return out


@dataclass
class LengthBucket:
    x: np.ndarray     # (N, T) int32
    y: np.ndarray     # (N, T) int32
    mask: np.ndarray  # (N, T) uint8


@dataclass
class CharDataset:
    buckets: List[LengthBucket]
    bucket_probs: List[float]
    fact_pool: LengthBucket
    reason_pool: LengthBucket
    reason_pools: Dict[str, LengthBucket]
    eval_splits: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[str, str]]]]
    total_train: int
    n_facts: int


def _make_example(prompt: str, answer: str) -> Tuple[List[int], List[int], List[int]]:
    p_ids = encode(prompt, add_bos=True, add_eos=False)
    a_ids = encode(answer, add_bos=False, add_eos=True)
    full = p_ids + a_ids
    assert len(full) <= MAX_SEQ_LEN + 1, f"Seq too long ({len(full)}): {prompt} -> {answer}"
    return full[:-1], full[1:], [0] * (len(p_ids) - 1) + [1] * len(a_ids)


def _pack_to_len(examples: List[Tuple[List[int], List[int], List[int]]], max_len: int):
    N = len(examples)
    xs = np.full((N, max_len), PAD_ID, dtype=np.int32)
    ys = np.full((N, max_len), PAD_ID, dtype=np.int32)
    ms = np.zeros((N, max_len), dtype=np.uint8)
    for i, (x, y, m) in enumerate(examples):
        L = len(x)
        xs[i, :L] = x
        ys[i, :L] = y
        ms[i, :L] = m
    return xs, ys, ms


def build_dataset(seed: int = 42, n_facts: int = 1000) -> CharDataset:
    rng = random.Random(seed)

    # 1. Unique multi-word facts (1-to-9 word subjects x 8 relations), sorted short->long for curriculum waves!
    n_ent = max(32, (n_facts + len(RELATIONS) - 1) // len(RELATIONS))
    entities = _build_unique_phrases(rng, _NOUNS["ally"], n=n_ent)
    fact_map: Dict[Tuple[str, str], str] = {}

    allies = entities.copy()
    rng.shuffle(allies)
    for s, a in zip(entities, allies):
        fact_map[(s, "ally")] = a

    for rel in RELATIONS[1:]:
        pool = _build_unique_phrases(rng, _NOUNS[rel], n=n_ent)
        rng.shuffle(pool)
        for s, val in zip(entities, pool):
            fact_map[(s, rel)] = val

    eval_raw: Dict[str, List[Tuple[List[int], List[int], List[int]]]] = {
        "fact1_mw": [],
        "arith_add_ood": [],
        "arith_mul_ood": [],
        "arith_div_ood": [],
        "trig_ood": [],
        "reverse_ood": [],
    }
    eval_text: Dict[str, List[Tuple[str, str]]] = {k: [] for k in eval_raw}

    fact1_all = []
    for s in entities:
        for rel in RELATIONS:
            prompt = f"F:{s}|{rel}="
            ans = fact_map[(s, rel)]
            ex = _make_example(prompt, ans)
            fact1_all.append((ex, prompt, ans))
    rng.shuffle(fact1_all)
    fact1_all = fact1_all[:n_facts]
    # Sort shortest-to-longest so progressive curriculum waves master compact facts first, then 9-word facts!
    fact1_all.sort(key=lambda item: len(item[0][0]))

    fact_train_ex = []
    for idx, (ex, prompt, ans) in enumerate(fact1_all):
        fact_train_ex.append(ex)
        if idx < min(1000, n_facts):
            eval_raw["fact1_mw"].append(ex)
            eval_text["fact1_mw"].append((prompt, ans))

    reason_by_task: Dict[str, List[Tuple[List[int], List[int], List[int]]]] = {
        "add": [], "mul": [], "div": [], "trig": [], "rev": [],
    }

    # 2. 2-digit Addition (0..49 + 0..49, 1,200 train / 200 OOD)
    add_pairs = [(a, b) for a in range(50) for b in range(50)]
    rng.shuffle(add_pairs)
    for idx, (a, b) in enumerate(add_pairs[:1400]):
        prompt, ans = f"A:{a}+{b}=", str(a + b)
        ex = _make_example(prompt, ans)
        if idx < 1200:
            reason_by_task["add"].append(ex)
        else:
            eval_raw["arith_add_ood"].append(ex)
            eval_text["arith_add_ood"].append((prompt, ans))

    # 3. Multiplication (2..29 * 2..29, 640 train / 144 OOD)
    mul_pairs = [(a, b) for a in range(2, 30) for b in range(2, 30)]
    rng.shuffle(mul_pairs)
    for idx, (a, b) in enumerate(mul_pairs):
        prompt, ans = f"X:{a}*{b}=", str(a * b)
        ex = _make_example(prompt, ans)
        if idx < 640:
            reason_by_task["mul"].append(ex)
        else:
            eval_raw["arith_mul_ood"].append(ex)
            eval_text["arith_mul_ood"].append((prompt, ans))

    # 4. Exact Integer Division (a/b = q for b in 2..25, q in 2..30, 560 train / 136 OOD)
    div_pairs = [(b * q, b, q) for b in range(2, 26) for q in range(2, 31)]
    rng.shuffle(div_pairs)
    for idx, (a, b, q) in enumerate(div_pairs):
        prompt, ans = f"D:{a}/{b}=", str(q)
        ex = _make_example(prompt, ans)
        if idx < 560:
            reason_by_task["div"].append(ex)
        else:
            eval_raw["arith_div_ood"].append(ex)
            eval_text["arith_div_ood"].append((prompt, ans))

    # 5. Trigonometry: sin(deg), cos(deg), tan(deg) (degrees 0..358 step 2, 2-decimal output)
    trig_items = []
    for deg in range(0, 360, 2):
        rad = math.radians(deg)
        trig_items.append((f"T:sin({deg})=", f"{math.sin(rad):.2f}"))
        trig_items.append((f"T:cos({deg})=", f"{math.cos(rad):.2f}"))
        if abs(math.cos(rad)) > 0.12:
            trig_items.append((f"T:tan({deg})=", f"{math.tan(rad):.2f}"))
    rng.shuffle(trig_items)
    split_t = int(0.8 * len(trig_items))
    for idx, (prompt, ans) in enumerate(trig_items):
        ex = _make_example(prompt, ans)
        if idx < split_t:
            reason_by_task["trig"].append(ex)
        elif len(eval_raw["trig_ood"]) < 150:
            eval_raw["trig_ood"].append(ex)
            eval_text["trig_ood"].append((prompt, ans))

    # 6. Mixed-case + digit string reversal (3-6 chars, 700 train / 150 OOD)
    alpha = string.ascii_lowercase + string.ascii_uppercase + string.digits
    seen_rev = set()
    rev_list = []
    while len(rev_list) < 850:
        w = "".join(rng.choice(alpha) for _ in range(rng.randint(3, 6)))
        if w not in seen_rev:
            seen_rev.add(w)
            rev_list.append(w)
    for idx, w in enumerate(rev_list):
        prompt, ans = f"R:{w}=", w[::-1]
        ex = _make_example(prompt, ans)
        if idx < 700:
            reason_by_task["rev"].append(ex)
        else:
            eval_raw["reverse_ood"].append(ex)
            eval_text["reverse_ood"].append((prompt, ans))

    reason_train_ex = [ex for lst in reason_by_task.values() for ex in lst]
    train_ex = fact_train_ex + reason_train_ex

    # Length buckets (kept for compatibility)
    bucket_bounds = [20, 36, 56, 84, MAX_SEQ_LEN]
    grouped: List[List[Tuple[List[int], List[int], List[int]]]] = [[] for _ in bucket_bounds]
    for ex in train_ex:
        L = len(ex[0])
        for b_idx, bound in enumerate(bucket_bounds):
            if L <= bound:
                grouped[b_idx].append(ex)
                break
    buckets, counts = [], []
    for g in grouped:
        if not g:
            continue
        rng.shuffle(g)
        mlen = max(len(e[0]) for e in g)
        bx, by, bm = _pack_to_len(g, mlen)
        buckets.append(LengthBucket(bx, by, bm))
        counts.append(len(g))
    total = sum(counts)
    bucket_probs = [c / total for c in counts]

    # Fact pool (sorted short->long for curriculum) + per-task reasoning pools (for stratified B=16)
    f_mlen = max(len(e[0]) for e in fact_train_ex)
    fx, fy, fm = _pack_to_len(fact_train_ex, f_mlen)
    fact_pool = LengthBucket(fx, fy, fm)

    r_mlen = max(len(e[0]) for e in reason_train_ex)
    rx, ry, rm = _pack_to_len(reason_train_ex, r_mlen)
    reason_pool = LengthBucket(rx, ry, rm)

    reason_pools = {}
    for k, lst in reason_by_task.items():
        ml = max(len(e[0]) for e in lst)
        tx, ty, tm = _pack_to_len(lst, ml)
        reason_pools[k] = LengthBucket(tx, ty, tm)

    eval_splits = {}
    for k, ex_list in eval_raw.items():
        mlen = max(len(e[0]) for e in ex_list)
        ex_x, ex_y, ex_m = _pack_to_len(ex_list, mlen)
        eval_splits[k] = (ex_x, ex_y, ex_m, eval_text[k])

    return CharDataset(
        buckets=buckets,
        bucket_probs=bucket_probs,
        fact_pool=fact_pool,
        reason_pool=reason_pool,
        reason_pools=reason_pools,
        eval_splits=eval_splits,
        total_train=total,
        n_facts=len(fact1_all),
    )


def _pack_str_pairs(pairs: List[Tuple[str, str]]) -> LengthBucket:
    """Vectorized C-speed encoder & packer for large (prompt, answer) lists (identical to _make_example)."""
    lut = np.full(256, -1, dtype=np.int32)
    for ch, idx in STOI.items():
        if len(ch) == 1:
            lut[ord(ch)] = idx

    N = len(pairs)
    p_lens = [len(p) for p, _ in pairs]
    a_lens = [len(a) for _, a in pairs]
    max_len = max(pl + al + 1 for pl, al in zip(p_lens, a_lens))
    assert max_len <= MAX_SEQ_LEN, f"Dialogue exceeds MAX_SEQ_LEN={MAX_SEQ_LEN}: max_len={max_len}"

    # Encode all characters in a single vectorized C pass
    big = "".join(p + a for p, a in pairs).encode("ascii")
    flat_ids = lut[np.frombuffer(big, dtype=np.uint8)]
    if (flat_ids < 0).any():
        bad_pos = int(np.flatnonzero(flat_ids < 0)[0])
        raise KeyError(f"Out-of-vocab char {chr(big[bad_pos])!r} at flat offset {bad_pos}")

    xs = np.full((N, max_len), PAD_ID, dtype=np.int32)
    ys = np.full((N, max_len), PAD_ID, dtype=np.int32)
    ms = np.zeros((N, max_len), dtype=np.uint8)

    pos = 0
    for i in range(N):
        pl = p_lens[i]
        al = a_lens[i]
        tot = pl + al
        seg = flat_ids[pos:pos + tot]
        pos += tot
        xs[i, 0] = BOS_ID
        xs[i, 1:tot + 1] = seg
        ys[i, 0:tot] = seg
        ys[i, tot] = EOS_ID
        ms[i, pl:tot + 1] = 1
    return LengthBucket(xs, ys, ms)


def build_chatbot_dataset(seed: int = 42) -> CharDataset:
    """
    10x-Diversity 1-to-3 Epoch Zero-Leakage Conversational Benchmark (~400,000 unique train dialogues, <=128 chars):
      Over 50k steps (B=16 -> 800,000 draws), every bucket sees ~1.9-2.2 epochs (zero memorization shortcuts!).
      1. chat_know_ood   : ~70,000 dialogues over ~450 real-world facts x 30+ compositional phrasings vs strictly unseen OOD
      2. chat_memory_ood : ~75,000 2-turn single- & multi-fact memory over 10 attributes & 60k+ entities vs disjoint OOD
      3. chat_math_ood   : ~75,000 natural-English +, -, *, / word problems (40+ phrasings) vs 200 disjoint (op,a,b) OOD
      4. chat_logic_ood  : ~75,000 comparisons, parity/divisibility & 4-order transitive chains vs 170 disjoint OOD
      5. chat_string_ood : ~51,000 reverse/first/last/2nd/length/vowels (30 phrasings) over 17k words vs 120 disjoint OOD
      6. chat_social_ood : ~50,000 dialogues over ~100 conversational intents x 20+ phrasings vs 40 unseen OOD phrasings
    All splits enforce strict zero-leakage assertions (zero shared prompts, entities, words, numbers, or math pairs).
    """
    rng = random.Random(seed)

    def _gen_words(count: int, min_len: int, max_len: int, capitalize: bool, exclude: set) -> List[str]:
        cons = "bcdfghjklmnprstvwz"
        vows = "aeiou"
        out = []
        seen = set(exclude)
        while len(out) < count:
            ln = rng.randint(min_len, max_len)
            w = "".join(rng.choice(cons if i % 2 == 0 else vows) for i in range(ln))
            if capitalize:
                w = w.capitalize()
            if w not in seen:
                seen.add(w)
                out.append(w)
        return out

    # =========================================================================
    # Disjoint Entity & Vocabulary Pools (60,000+ train entities, 100% disjoint from OOD!)
    # =========================================================================
    seed_ood_names = ["Dante", "Freya", "Kian", "Nadia", "Bram", "Sora", "Vito", "Tessa", "Cyrus", "Elise", "Youcef", "Yara"]
    ood_names = seed_ood_names + _gen_words(38, 4, 7, True, set(seed_ood_names))
    train_names = _gen_words(20000, 3, 7, True, set(ood_names))
    assert set(train_names).isdisjoint(set(ood_names))

    seed_ood_cities = ["Porto", "Milan", "Prague", "Vienna", "Zurich", "Lisbon", "Dublin", "Athens"]
    ood_cities = seed_ood_cities + _gen_words(16, 4, 7, True, set(seed_ood_cities) | set(ood_names))
    train_cities = _gen_words(12000, 4, 7, True, set(ood_cities))
    assert set(train_cities).isdisjoint(set(ood_cities))

    seed_ood_langs = ["Kotlin", "Elixir", "Haskell", "OCaml", "Nim", "Fortran"]
    ood_langs = seed_ood_langs + _gen_words(14, 3, 7, True, set(seed_ood_langs))
    train_langs = _gen_words(10000, 3, 7, True, set(ood_langs))
    assert set(train_langs).isdisjoint(set(ood_langs))

    seed_ood_things = ["turtle", "parrot", "rabbit", "ferret", "violet", "amber", "indigo", "silver"]
    ood_things = seed_ood_things + _gen_words(22, 4, 7, False, set(seed_ood_things))
    train_things = _gen_words(18000, 3, 7, False, set(ood_things))
    assert set(train_things).isdisjoint(set(ood_things))

    seed_ood_words = ["galaxy", "planet", "silver", "garden", "bridge", "castle", "rocket", "shadow", "winter", "python"]
    ood_words = seed_ood_words + _gen_words(110, 4, 8, False, set(seed_ood_words))
    train_words = _gen_words(17000, 4, 8, False, set(ood_words))
    assert set(train_words).isdisjoint(set(ood_words))

    # =========================================================================
    # 1. 10x World Knowledge (~450 distinct real-world facts x 30+ phrasings -> ~70,000 train, 200 OOD!)
    # =========================================================================
    know_openers = [
        "", "Hey, ", "Hi, ", "Hello, ", "Quick question: ", "Please tell me, ", "Can you tell me, ",
        "Could you explain: ", "Do you know ", "Help me understand: ", "I wonder, ", "Assistant, ",
        "Briefly, ", "In simple words, ", "Tell me: ", "Question: ", "Just curious, ", "Remind me: ",
        "Could you share ", "I forgot: ", "Let me ask: ", "Short answer please: ", "Out of curiosity, ",
        "Explain simply: ", "Can you answer: ", "Quickly, ", "Real quick: ", "Mind answering: ",
    ]
    know_ood_openers = ["Kindly clarify: ", "I would like to know: ", "Could you clarify: "]

    # Structured family A: 100 World Countries & Capitals
    capitals = [
        ("France", "Paris"), ("Japan", "Tokyo"), ("Italy", "Rome"), ("Spain", "Madrid"),
        ("Germany", "Berlin"), ("Egypt", "Cairo"), ("Brazil", "Brasilia"), ("Canada", "Ottawa"),
        ("United Kingdom", "London"), ("United States", "Washington DC"), ("China", "Beijing"), ("India", "New Delhi"),
        ("Russia", "Moscow"), ("Australia", "Canberra"), ("Mexico", "Mexico City"), ("Argentina", "Buenos Aires"),
        ("South Korea", "Seoul"), ("Turkey", "Ankara"), ("Greece", "Athens"), ("Portugal", "Lisbon"),
        ("Netherlands", "Amsterdam"), ("Belgium", "Brussels"), ("Switzerland", "Bern"), ("Austria", "Vienna"),
        ("Sweden", "Stockholm"), ("Norway", "Oslo"), ("Denmark", "Copenhagen"), ("Finland", "Helsinki"),
        ("Poland", "Warsaw"), ("Czechia", "Prague"), ("Hungary", "Budapest"), ("Romania", "Bucharest"),
        ("Ukraine", "Kyiv"), ("Ireland", "Dublin"), ("Iceland", "Reykjavik"), ("Morocco", "Rabat"),
        ("Tunisia", "Tunis"), ("Algeria", "Algiers"), ("Kenya", "Nairobi"), ("Nigeria", "Abuja"),
        ("South Africa", "Pretoria"), ("Ethiopia", "Addis Ababa"), ("Ghana", "Accra"), ("Senegal", "Dakar"),
        ("Thailand", "Bangkok"), ("Vietnam", "Hanoi"), ("Indonesia", "Jakarta"), ("Philippines", "Manila"),
        ("Malaysia", "Kuala Lumpur"), ("Singapore", "Singapore"), ("Pakistan", "Islamabad"), ("Bangladesh", "Dhaka"),
        ("Iran", "Tehran"), ("Iraq", "Baghdad"), ("Saudi Arabia", "Riyadh"), ("Jordan", "Amman"),
        ("Lebanon", "Beirut"), ("Qatar", "Doha"), ("Oman", "Muscat"), ("Kuwait", "Kuwait City"),
        ("Peru", "Lima"), ("Chile", "Santiago"), ("Colombia", "Bogota"), ("Venezuela", "Caracas"),
        ("Ecuador", "Quito"), ("Bolivia", "Sucre"), ("Uruguay", "Montevideo"), ("Paraguay", "Asuncion"),
        ("Cuba", "Havana"), ("Jamaica", "Kingston"), ("Panama", "Panama City"), ("Costa Rica", "San Jose"),
        ("New Zealand", "Wellington"), ("Fiji", "Suva"), ("Nepal", "Kathmandu"), ("Sri Lanka", "Colombo"),
        ("Mongolia", "Ulaanbaatar"), ("Kazakhstan", "Astana"), ("Uzbekistan", "Tashkent"), ("Georgia", "Tbilisi"),
        ("Armenia", "Yerevan"), ("Azerbaijan", "Baku"), ("Croatia", "Zagreb"), ("Serbia", "Belgrade"),
        ("Bulgaria", "Sofia"), ("Slovakia", "Bratislava"), ("Slovenia", "Ljubljana"), ("Estonia", "Tallinn"),
        ("Latvia", "Riga"), ("Lithuania", "Vilnius"), ("Luxembourg", "Luxembourg"), ("Malta", "Valletta"),
        ("Cyprus", "Nicosia"), ("Albania", "Tirana"), ("Belarus", "Minsk"), ("Moldova", "Chisinau"),
        ("Cambodia", "Phnom Penh"), ("Laos", "Vientiane"), ("Myanmar", "Naypyidaw"), ("Taiwan", "Taipei"),
    ]
    cap_train_q = [
        "what is the capital of {c}?", "which city is the capital of {c}?", "name the capital of {c}.",
        "where is the capital of {c}?", "what city serves as {c}'s capital?", "tell me {c}'s capital city.",
        "which city governs {c} as capital?", "capital of {c}?", "give the capital city of {c}.",
        "identify the capital of {c}.", "what is {c}'s main capital?", "state the capital of {c}.",
    ]
    cap_ood_q = "which city is the official capital of {c}?"

    # Structured family B: 60 Chemical Elements (Name, Symbol, Property)
    elements = [
        ("Hydrogen", "H", "the lightest chemical element"), ("Helium", "He", "a light noble gas used in balloons"),
        ("Lithium", "Li", "a light metal used in batteries"), ("Beryllium", "Be", "a stiff lightweight metal"),
        ("Boron", "B", "a metalloid used in borosilicate glass"), ("Carbon", "C", "the basis of organic life"),
        ("Nitrogen", "N", "the main gas in Earth's air"), ("Oxygen", "O", "the gas humans breathe to live"),
        ("Fluorine", "F", "the most reactive halogen gas"), ("Neon", "Ne", "a noble gas that glows red-orange"),
        ("Sodium", "Na", "a reactive metal found in table salt"), ("Magnesium", "Mg", "a light metal in chlorophyll"),
        ("Aluminum", "Al", "a light metal used in aircraft"), ("Silicon", "Si", "the semiconductor inside microchips"),
        ("Phosphorus", "P", "an essential element in DNA and bones"), ("Sulfur", "S", "a bright yellow nonmetal"),
        ("Chlorine", "Cl", "a green-yellow disinfectant gas"), ("Argon", "Ar", "an inert gas in Earth's atmosphere"),
        ("Potassium", "K", "an alkali metal vital for nerves"), ("Calcium", "Ca", "a mineral that builds strong bones"),
        ("Titanium", "Ti", "a strong corrosion-resistant metal"), ("Chromium", "Cr", "a shiny metal used in stainless steel"),
        ("Manganese", "Mn", "a metal essential for steel alloys"), ("Iron", "Fe", "a magnetic metal used to make steel"),
        ("Cobalt", "Co", "a blue-pigment metal in batteries"), ("Nickel", "Ni", "a silvery metal used in coins"),
        ("Copper", "Cu", "a reddish metal used in electric wires"), ("Zinc", "Zn", "a metal that protects steel from rust"),
        ("Gallium", "Ga", "a metal that melts in your hand"), ("Germanium", "Ge", "a metalloid used in early transistors"),
        ("Arsenic", "As", "a toxic metalloid used in alloys"), ("Selenium", "Se", "a light-sensitive nonmetal"),
        ("Bromine", "Br", "a dark red liquid halogen"), ("Krypton", "Kr", "a noble gas used in flash lamps"),
        ("Rubidium", "Rb", "a soft alkali metal in atomic clocks"), ("Strontium", "Sr", "a metal that makes red fireworks"),
        ("Zirconium", "Zr", "a heat-resistant metal in ceramics"), ("Silver", "Ag", "the most conductive precious metal"),
        ("Cadmium", "Cd", "a soft bluish metal in old batteries"), ("Tin", "Sn", "a soft metal used in bronze and solder"),
        ("Iodine", "I", "a purple halogen vital for thyroid health"), ("Xenon", "Xe", "a heavy noble gas in ion thrusters"),
        ("Cesium", "Cs", "a gold alkali metal in atomic clocks"), ("Barium", "Ba", "a heavy metal used in green fireworks"),
        ("Tungsten", "W", "the metal with the highest melting point"), ("Platinum", "Pt", "a dense precious catalyst metal"),
        ("Gold", "Au", "a yellow precious metal that never rusts"), ("Mercury", "Hg", "a metal that is liquid at room temp"),
        ("Lead", "Pb", "a dense soft metal used in radiation shields"), ("Bismuth", "Bi", "a heavy metal forming rainbow crystals"),
        ("Radon", "Rn", "a radioactive noble gas from rocks"), ("Radium", "Ra", "a glowing radioactive element"),
        ("Uranium", "U", "a heavy fuel element in nuclear reactors"), ("Plutonium", "Pu", "a synthetic nuclear fuel element"),
        ("Vanadium", "V", "a hard metal used in tool steel"), ("Molybdenum", "Mo", "a high-melting alloy metal"),
        ("Palladium", "Pd", "a precious metal in catalytic converters"), ("Iridium", "Ir", "an ultra-dense corrosion-proof metal"),
        ("Osmium", "Os", "the densest naturally occurring element"), ("Scandium", "Sc", "a light aerospace alloy metal"),
    ]
    elem_train_q = [
        "what is the chemical symbol for {e}?", "give the periodic symbol of {e}.", "what is {e} in chemistry?",
        "tell me about the element {e}.", "symbol and role of {e}?", "describe element {e} briefly.",
        "which symbol represents {e}?", "explain the element {e}.", "what does {e} mean on the periodic table?",
        "short fact about {e}?", "what is {e} known for?", "identify the symbol for {e}.",
    ]
    elem_ood_q = "what chemical symbol and property define {e}?"

    # Structured family C: 60 Famous People, Creators, Scientists & Works
    creators = [
        ("William Shakespeare", "Hamlet", "wrote the play Hamlet"),
        ("Leonardo da Vinci", "the Mona Lisa", "painted the Mona Lisa"),
        ("Albert Einstein", "relativity", "formulated the theory of relativity"),
        ("Isaac Newton", "laws of motion", "discovered the laws of motion and gravity"),
        ("Marie Curie", "radium", "discovered polonium and radium"),
        ("Alan Turing", "Turing machine", "founded modern computer science"),
        ("Ada Lovelace", "first algorithm", "wrote the first computer algorithm"),
        ("Charles Darwin", "evolution", "proposed evolution by natural selection"),
        ("Nikola Tesla", "AC power", "pioneered alternating current electricity"),
        ("Thomas Edison", "the light bulb", "developed the practical electric light bulb"),
        ("Galileo Galilei", "telescope astronomy", "observed Jupiter's moons with a telescope"),
        ("Johannes Kepler", "planetary orbits", "discovered the laws of planetary motion"),
        ("Nicolaus Copernicus", "heliocentrism", "placed the Sun at the center of the solar system"),
        ("Louis Pasteur", "pasteurization", "developed germ theory and pasteurization"),
        ("Alexander Fleming", "penicillin", "discovered the antibiotic penicillin"),
        ("Rosalind Franklin", "DNA X-ray", "captured the X-ray image of DNA's double helix"),
        ("Gregor Mendel", "genetics", "discovered the basic laws of inheritance"),
        ("Michael Faraday", "electromagnetism", "discovered electromagnetic induction"),
        ("James Clerk Maxwell", "Maxwell equations", "unified electricity, magnetism, and light"),
        ("Richard Feynman", "quantum electrodynamics", "co-created quantum electrodynamics"),
        ("Niels Bohr", "atomic model", "proposed quantized electron orbits in atoms"),
        ("Max Planck", "quantum theory", "founded quantum theory with Planck's constant"),
        ("Grace Hopper", "first compiler", "built the first compiler and helped design COBOL"),
        ("Tim Berners-Lee", "the World Wide Web", "invented the World Wide Web and HTTP"),
        ("Linus Torvalds", "Linux and Git", "created the Linux kernel and Git"),
        ("Guido van Rossum", "Python", "created the Python programming language"),
        ("Dennis Ritchie", "the C language", "created C and co-created Unix"),
        ("Ken Thompson", "Unix", "co-created Unix and the Go language"),
        ("Bjarne Stroustrup", "C++", "created the C++ programming language"),
        ("Claude Shannon", "information theory", "founded digital information theory"),
        ("John von Neumann", "stored-program architecture", "designed modern computer architecture"),
        ("Euclid", "geometry", "wrote Elements, the foundation of geometry"),
        ("Pythagoras", "the Pythagorean theorem", "is famous for a2 + b2 = c2 in right triangles"),
        ("Archimedes", "buoyancy", "discovered the principle of buoyancy and levers"),
        ("Leonhard Euler", "graph theory", "pioneered graph theory and mathematical notation"),
        ("Carl Friedrich Gauss", "number theory", "made major discoveries in number theory and statistics"),
        ("Emmy Noether", "abstract algebra", "linked symmetries to conservation laws in physics"),
        ("Srinivasa Ramanujan", "infinite series", "discovered remarkable formulas for pi and partitions"),
        ("Katherine Johnson", "orbital mechanics", "calculated trajectories for NASA spaceflights"),
        ("Margaret Hamilton", "Apollo flight software", "led the software team for Apollo 11"),
        ("Vincent van Gogh", "Starry Night", "painted The Starry Night"),
        ("Pablo Picasso", "Guernica", "co-founded Cubism and painted Guernica"),
        ("Michelangelo", "the Sistine Chapel", "painted the Sistine Chapel ceiling and sculpted David"),
        ("Claude Monet", "Impressionism", "founded French Impressionist painting"),
        ("Wolfgang Amadeus Mozart", "classical symphonies", "composed over 600 classical works"),
        ("Ludwig van Beethoven", "the Ninth Symphony", "composed the Ninth Symphony while deaf"),
        ("Johann Sebastian Bach", "Baroque music", "mastered Baroque counterpoint and fugues"),
        ("Jane Austen", "Pride and Prejudice", "wrote Pride and Prejudice"),
        ("Mary Shelley", "Frankenstein", "wrote the science fiction novel Frankenstein"),
        ("George Orwell", "1984", "wrote the dystopian novel 1984"),
        ("Jules Verne", "Twenty Thousand Leagues", "pioneered adventure science fiction"),
        ("Homer", "the Odyssey", "composed the epic poems Iliad and Odyssey"),
        ("Miguel de Cervantes", "Don Quixote", "wrote the novel Don Quixote"),
        ("Victor Hugo", "Les Miserables", "wrote Les Miserables"),
        ("Fyodor Dostoevsky", "Crime and Punishment", "wrote Crime and Punishment"),
        ("Leo Tolstoy", "War and Peace", "wrote War and Peace"),
        ("Wright brothers", "powered flight", "achieved the first powered airplane flight"),
        ("Johannes Gutenberg", "the printing press", "invented the movable-type printing press"),
        ("Alexander Graham Bell", "the telephone", "patented the first practical telephone"),
        ("Guglielmo Marconi", "long-distance radio", "pioneered long-distance radio transmission"),
    ]
    cr_train_q = [
        "who is famous for {w}?", "who created or discovered {w}?", "what did {p} do?",
        "why is {p} famous?", "tell me {p}'s main achievement.", "who is behind {w}?",
        "name the figure linked to {w}.", "what is {p} known for?", "summarize {p}'s work.",
        "who pioneered {w}?", "contribution of {p}?", "which person is tied to {w}?",
    ]
    cr_ood_q = "what major legacy is {p} remembered for?"

    # Structured family D: 130 Science, Space, Earth, Biology & Math Concepts
    # Structured family E: 100 Tech, CS, Python, Web & AI Concepts
    # Total across A(100)+B(60)+C(60)+D(130)+E(100) = 450 distinct real-world facts!
    concept_facts = [
        # Astronomy, Physics, Earth & Time (65)
        ("why the sky is blue", "Air scatters sunlight, and blue light scatters more than red."),
        ("gravity", "Gravity pulls objects with mass toward each other."),
        ("photosynthesis", "Plants use sunlight, water, and CO2 to make sugar and oxygen."),
        ("the largest planet", "Jupiter is the largest planet in our solar system."),
        ("the Red Planet", "Mars is called the Red Planet because of iron oxide dust."),
        ("Mercury", "Mercury is the smallest planet and closest to the Sun."),
        ("Venus", "Venus is the hottest planet due to a thick CO2 atmosphere."),
        ("Earth", "Earth is the third planet from the Sun and supports liquid water."),
        ("Saturn", "Saturn is famous for its bright rings made of ice and rock."),
        ("Uranus", "Uranus is an ice giant that rotates tilted on its side."),
        ("Neptune", "Neptune is the farthest major planet with supersonic winds."),
        ("the Sun", "The Sun is a star that fuses hydrogen into helium for energy."),
        ("the Moon", "The Moon is Earth's natural satellite that drives ocean tides."),
        ("the Milky Way", "The Milky Way is the barred spiral galaxy containing our solar system."),
        ("a black hole", "A black hole is a region where gravity traps even light."),
        ("a light-year", "A light-year is the distance light travels in one year."),
        ("the speed of light", "Light travels at about 300,000 kilometers per second in vacuum."),
        ("the speed of sound", "Sound travels at about 343 meters per second in room air."),
        ("boiling point of water", "Water boils at 100 degrees Celsius at sea level."),
        ("freezing point of water", "Water freezes at 0 degrees Celsius at standard pressure."),
        ("H2O", "H2O is water, made of two hydrogen atoms and one oxygen atom."),
        ("CO2", "CO2 is carbon dioxide, a greenhouse gas exhaled by animals."),
        ("pH scale", "The pH scale measures acidity from 0 to 14, with 7 neutral."),
        ("kinetic energy", "Kinetic energy is the energy of an object in motion."),
        ("potential energy", "Potential energy is stored energy based on position or state."),
        ("inertia", "Inertia is an object's tendency to resist changes in motion."),
        ("friction", "Friction is a force that opposes sliding between two surfaces."),
        ("electricity", "Electricity is the flow of electric charge through a conductor."),
        ("magnetism", "Magnetism is a force produced by moving electric charges."),
        ("an atom", "An atom has a nucleus of protons and neutrons with orbiting electrons."),
        ("a molecule", "A molecule is two or more atoms chemically bonded together."),
        ("evaporation", "Evaporation turns liquid water into vapor using heat."),
        ("condensation", "Condensation turns water vapor back into liquid droplets."),
        ("Earth's continents", "There are 7 continents on Earth."),
        ("the largest ocean", "The Pacific Ocean is the largest ocean on Earth."),
        ("the longest river", "The Nile and Amazon are Earth's longest river systems."),
        ("Mount Everest", "Mount Everest is the highest mountain above sea level."),
        ("the Sahara", "The Sahara is the largest hot desert in the world."),
        ("the Equator", "The Equator is the imaginary line dividing Earth into north and south."),
        ("hours in a day", "There are 24 hours in a day."),
        ("days in a year", "A standard year has 365 days, and a leap year has 366."),
        ("seconds in a minute", "There are 60 seconds in one minute and 3600 in an hour."),
        ("plate tectonics", "Plate tectonics explains how Earth's crust plates move and cause quakes."),
        ("a volcano", "A volcano is an opening in Earth's crust that erupts magma."),
        ("the ozone layer", "The ozone layer absorbs harmful ultraviolet radiation from the Sun."),
        ("greenhouse effect", "Greenhouse gases trap heat in Earth's atmosphere."),
        ("a rainbow", "Rainbows form when raindrops refract and reflect sunlight into colors."),
        ("thunder and lightning", "Lightning heats air rapidly, creating the shockwave we hear as thunder."),
        ("seasons on Earth", "Seasons happen because Earth's axis is tilted as it orbits the Sun."),
        ("solar eclipse", "A solar eclipse occurs when the Moon passes between Earth and the Sun."),
        # Biology, Human Body & Nature (50)
        ("DNA", "DNA is the molecule that carries genetic instructions for life."),
        ("RNA", "RNA helps translate DNA instructions into proteins inside cells."),
        ("a cell", "A cell is the basic structural and functional unit of life."),
        ("mitochondria", "Mitochondria generate chemical energy ATP for the cell."),
        ("the human heart", "The human heart has four chambers that pump blood around the body."),
        ("human lungs", "Lungs take in oxygen from air and remove carbon dioxide from blood."),
        ("the human brain", "The brain controls thought, memory, emotion, and body movement."),
        ("red blood cells", "Red blood cells carry oxygen using the protein hemoglobin."),
        ("white blood cells", "White blood cells defend the body against infections."),
        ("human bones", "An adult human skeleton has 206 bones."),
        ("human skin", "Skin is the body's largest organ and protects against germs."),
        ("breathing gas", "Humans breathe in oxygen and breathe out carbon dioxide."),
        ("a mammal", "Mammals are warm-blooded animals with hair that nurse their young."),
        ("a reptile", "Reptiles are cold-blooded vertebrates covered in dry scales."),
        ("an amphibian", "Amphibians like frogs live both in water and on land."),
        ("a bird", "Birds are warm-blooded vertebrates with feathers and wings."),
        ("an insect", "Insects have six legs, three body segments, and an exoskeleton."),
        ("a spider", "Spiders are arachnids with eight legs and no wings."),
        ("the blue whale", "The blue whale is the largest animal ever known to live."),
        ("the cheetah", "The cheetah is the fastest land animal on Earth."),
        ("honeybees", "Honeybees pollinate flowers and make honey from nectar."),
        ("octopuses", "Octopuses have eight arms, three hearts, and blue blood."),
        ("penguins", "Penguins are flightless seabirds adapted for swimming."),
        ("chlorophyll", "Chlorophyll is the green pigment that absorbs sunlight in plants."),
        ("pollination", "Pollination transfers pollen so flowering plants can produce seeds."),
        ("a fungus", "Fungi like mushrooms decompose organic matter and absorb nutrients."),
        ("bacteria", "Bacteria are single-celled microscopic organisms without a nucleus."),
        ("a virus", "A virus is genetic material in a protein coat that replicates inside hosts."),
        ("vaccines", "Vaccines train the immune system to recognize pathogens safely."),
        ("antibiotics", "Antibiotics kill bacteria but do not treat viral infections."),
        ("evolution", "Evolution is the change in inherited traits of species over generations."),
        ("an ecosystem", "An ecosystem is a community of living organisms and their environment."),
        ("a food chain", "A food chain shows how energy flows from plants to predators."),
        ("hibernation", "Hibernation lets animals save energy by slowing metabolism in winter."),
        ("migration", "Migration is the seasonal movement of animals between regions."),
        # Math Concepts (15)
        ("a prime number", "A prime number is greater than 1 and divisible only by 1 and itself."),
        ("pi", "Pi is the ratio of a circle's circumference to its diameter, about 3.14159."),
        ("a triangle", "A triangle has three sides whose interior angles sum to 180 degrees."),
        ("a square", "A square has four equal sides and four 90-degree right angles."),
        ("a circle", "A circle is all points at an equal radius from a center point."),
        ("a fraction", "A fraction represents a part of a whole as numerator over denominator."),
        ("a percentage", "A percentage expresses a number as parts per hundred."),
        ("an exponent", "An exponent tells how many times to multiply a base by itself."),
        ("a square root", "The square root of x is a number that multiplies by itself to give x."),
        ("mean average", "The mean is the sum of all values divided by the count of values."),
        ("median", "The median is the middle value when numbers are sorted in order."),
        ("probability", "Probability measures how likely an event is from 0 to 1."),
        ("a derivative", "A derivative measures the instantaneous rate of change of a function."),
        ("an integral", "An integral accumulates quantities such as the area under a curve."),
        ("a matrix", "A matrix is a rectangular grid of numbers used in linear algebra."),
        # Tech, CS, Python, Web, Linux & AI (100)
        ("reversing a Python list", "Use my_list[::-1] for a copy, or my_list.reverse() in place."),
        ("a coding variable", "A variable is a named container that stores a value in memory."),
        ("a coding function", "A function is a reusable block of code that performs a specific task."),
        ("a coding loop", "A loop repeats a block of code while a condition holds true."),
        ("HTTP 404", "HTTP 404 means the server could not find the requested resource."),
        ("HTTP 200", "HTTP 200 OK means the web request succeeded."),
        ("HTTP 500", "HTTP 500 means the server encountered an unexpected internal error."),
        ("computer RAM", "RAM is fast temporary memory your computer uses for active programs."),
        ("a CPU", "The CPU is the central processor that executes program instructions."),
        ("a GPU", "A GPU runs thousands of parallel math operations for graphics and AI."),
        ("an SSD", "An SSD stores data permanently on fast flash memory with no moving parts."),
        ("Git", "Git is a version control system that tracks changes in source code."),
        ("an API", "An API lets two software programs talk and exchange data safely."),
        ("a neural network", "A neural network learns patterns by adjusting weights across layers."),
        ("binary numbers", "Binary is a base-2 number system using only 0 and 1."),
        ("hexadecimal", "Hexadecimal is base-16 notation using digits 0-9 and letters A-F."),
        ("an algorithm", "An algorithm is a clear step-by-step recipe for solving a problem."),
        ("a Python dictionary", "A Python dict stores key-value pairs for fast lookup, like dict(a=1)."),
        ("a Python tuple", "A Python tuple is an ordered collection that cannot be modified."),
        ("a Python set", "A Python set stores unique unordered elements with fast membership tests."),
        ("recursion", "Recursion is when a function calls itself until reaching a base case."),
        ("a software bug", "A bug is an error in code that causes wrong or unexpected behavior."),
        ("debugging", "Debugging is the process of finding and fixing errors in code."),
        ("a compiler", "A compiler translates source code into machine code before running."),
        ("an interpreter", "An interpreter executes source code line by line at runtime."),
        ("an operating system", "An OS manages hardware, memory, files, and running programs."),
        ("Linux", "Linux is an open-source operating system kernel used on servers and devices."),
        ("a shell terminal", "A shell lets you run text commands to control your computer."),
        ("SQL", "SQL is a language for querying and managing relational databases."),
        ("JSON", "JSON is a lightweight text format for structured key-value data."),
        ("HTML", "HTML defines the structure and content of web pages."),
        ("CSS", "CSS controls the visual layout, colors, and fonts of web pages."),
        ("JavaScript", "JavaScript adds interactive behavior to web pages in the browser."),
        ("DNS", "DNS translates human domain names into numeric IP addresses."),
        ("an IP address", "An IP address uniquely identifies a device on a network."),
        ("TCP", "TCP delivers network packets reliably and in the correct order."),
        ("UDP", "UDP sends fast lightweight packets without delivery guarantees."),
        ("HTTPS", "HTTPS encrypts web traffic using TLS to protect privacy and integrity."),
        ("encryption", "Encryption scrambles data so only authorized keys can read it."),
        ("hashing", "Hashing maps data to a fixed-size fingerprint in one direction."),
        ("a hash table", "A hash table maps keys to values in near constant O(1) time."),
        ("a stack", "A stack is a last-in, first-out data structure supporting push and pop."),
        ("a queue", "A queue is a first-in, first-out data structure like a waiting line."),
        ("a linked list", "A linked list connects nodes where each node points to the next."),
        ("a binary tree", "A binary tree organizes nodes so each parent has at most two children."),
        ("a graph in CS", "A graph models items as vertices connected by edges."),
        ("binary search", "Binary search finds an item in sorted data in O(log n) steps."),
        ("Big-O notation", "Big-O describes how an algorithm's runtime or memory scales with input size."),
        ("dynamic programming", "Dynamic programming solves problems by caching overlapping subproblems."),
        ("object-oriented programming", "OOP organizes code into objects combining data and methods."),
        ("a class in coding", "A class is a blueprint for creating objects with shared attributes."),
        ("unit testing", "Unit tests check that small functions behave correctly on known inputs."),
        ("Docker", "Docker packages apps and dependencies into portable containers."),
        ("cloud computing", "Cloud computing provides on-demand servers and storage over the internet."),
        ("open source", "Open-source software shares its source code for anyone to inspect and improve."),
        ("a byte", "A byte consists of 8 bits and can represent 256 distinct values."),
        ("a cache", "A cache stores frequently used data in fast memory to speed up access."),
        ("multithreading", "Multithreading runs multiple execution paths concurrently inside one process."),
        ("a deadlock", "A deadlock occurs when two tasks wait forever for each other's locks."),
        ("regex", "A regular expression defines a search pattern for matching text."),
        ("gradient descent", "Gradient descent updates model weights downhill to reduce loss."),
        ("backpropagation", "Backpropagation computes weight gradients using the chain rule."),
        ("overfitting", "Overfitting happens when a model memorizes training data and fails on new data."),
        ("underfitting", "Underfitting happens when a model is too simple to capture patterns."),
        ("a transformer model", "A transformer uses self-attention to relate tokens across a sequence."),
        ("self-attention", "Self-attention lets each token weigh information from other tokens."),
        ("a tokenizer", "A tokenizer splits raw text into numeric IDs a neural model can process."),
        ("softmax", "Softmax turns raw logits into probabilities that sum to 1."),
        ("ReLU activation", "ReLU outputs x if positive and 0 otherwise, adding nonlinearity."),
        ("cross-entropy loss", "Cross-entropy measures how well predicted probabilities match true labels."),
        ("learning rate", "Learning rate controls the step size of each optimizer weight update."),
        ("weight decay", "Weight decay shrinks weights slightly each step to improve generalization."),
        ("dropout", "Dropout randomly zeroes activations during training to reduce overfitting."),
        ("batch size", "Batch size is the number of examples processed in one training step."),
        ("an epoch", "One epoch is a single full pass through the entire training dataset."),
        ("embedding vector", "An embedding maps discrete tokens into dense continuous vectors."),
        ("mixture of experts", "MoE routes each token to a subset of specialized sub-networks."),
        ("reinforcement learning", "RL trains an agent to maximize reward through trial and feedback."),
        ("fine-tuning", "Fine-tuning adapts a pretrained model to a specific task or style."),
        ("quantization", "Quantization stores weights in lower precision to save memory and speed."),
        ("SIMD AVX", "SIMD runs the same math operation on multiple numbers in one CPU instruction."),
        ("C++ pointers", "A pointer stores the memory address of another variable."),
        ("memory leak", "A memory leak occurs when allocated memory is never freed."),
        ("garbage collection", "Garbage collection automatically frees memory no longer referenced."),
        ("type safety", "Type safety catches mismatched data types to prevent runtime bugs."),
        ("functional programming", "Functional programming favors pure functions and immutable data."),
        ("REST API", "REST uses standard HTTP methods like GET and POST on resource URLs."),
        ("WebSockets", "WebSockets keep a persistent two-way connection open for live data."),
        ("OAuth", "OAuth lets apps access user accounts securely without sharing passwords."),
        ("SSH", "SSH provides an encrypted command-line connection to remote machines."),
        ("cron job", "A cron job runs scheduled commands automatically at set times."),
        ("virtual machine", "A VM emulates a full computer system inside a host machine."),
        ("bandwidth", "Bandwidth is the maximum data rate a network link can carry."),
        ("latency", "Latency is the delay between sending a request and receiving a reply."),
        ("load balancer", "A load balancer spreads incoming traffic across multiple servers."),
        ("CI/CD", "CI/CD automates testing and deploying code changes reliably."),
        ("Markdown", "Markdown is a simple plain-text syntax for formatting documents."),
        ("UTF-8", "UTF-8 is a variable-width text encoding supporting all Unicode characters."),
        ("ASCII", "ASCII is a 7-bit character code for English letters, digits, and symbols."),
        ("Shannon entropy", "Shannon entropy measures the average information content of a source."),
    ]
    con_train_q = [
        "what is {t}?", "explain {t}.", "define {t} simply.", "tell me about {t}.",
        "how would you describe {t}?", "what does {t} mean?", "give a short summary of {t}.",
        "what do you know about {t}?", "describe {t} in one sentence.", "briefly explain {t}.",
        "why is {t} important?", "help me understand {t}.", "summarize {t}.", "overview of {t}?",
    ]
    con_ood_q = "give a clear explanation of {t}."

    know_train_pairs: List[Tuple[str, str]] = []
    know_eval_pairs: List[Tuple[str, str]] = []

    def _add_know_variants(train_qs: List[str], ood_q: str, ans: str, n_ctx: int, add_eval: bool):
        # Mix base phrasings + contextualized user-intro & 2-turn wrappers
        for q in train_qs:
            op = know_openers[len(know_train_pairs) % len(know_openers)]
            body = (op + q) if op else (q[0].upper() + q[1:])
            pr = f"U: {body}\nA: "
            if len(pr) + len(ans) + 1 <= MAX_SEQ_LEN:
                know_train_pairs.append((pr, ans))
        for k in range(n_ctx):
            nm = train_names[(k * 19 + len(know_train_pairs)) % len(train_names)]
            q = train_qs[k % len(train_qs)]
            op = know_openers[(k // 2) % len(know_openers)]
            mode = k % 5
            if mode == 0:
                pr = f"U: {op}{q}\nA: " if op else f"U: {q[0].upper() + q[1:]}\nA: "
            elif mode == 1:
                pr = f"U: Hi, I am {nm}. {q[0].upper() + q[1:]}\nA: "
            elif mode == 2:
                pr = f"U: {nm} here! {op}{q}\nA: "
            elif mode == 3:
                pr = f"U: Hi!\nA: Hi {nm}!\nU: {q[0].upper() + q[1:]}\nA: "
            else:
                pr = f"U: Hey, {nm} asking: {q}\nA: "
            if len(pr) + len(ans) + 1 <= MAX_SEQ_LEN:
                know_train_pairs.append((pr, ans))
            else:
                pr_s = f"U: {nm}: {q}\nA: "
                if len(pr_s) + len(ans) + 1 <= MAX_SEQ_LEN:
                    know_train_pairs.append((pr_s, ans))
        if add_eval:
            op_ood = know_ood_openers[len(know_eval_pairs) % len(know_ood_openers)]
            pr_ood = f"U: {op_ood}{ood_q}\nA: "
            if len(pr_ood) + len(ans) + 1 <= MAX_SEQ_LEN:
                know_eval_pairs.append((pr_ood, ans))

    for i, (country, cap) in enumerate(capitals):
        tqs = [t.format(c=country) for t in cap_train_q]
        ans = f"The capital of {country} is {cap}."
        _add_know_variants(tqs, cap_ood_q.format(c=country), ans, n_ctx=145, add_eval=(i < 45))

    for i, (el, sym, prop) in enumerate(elements):
        tqs = [t.format(e=el) for t in elem_train_q]
        ans = f"{el} ({sym}) is {prop}."
        _add_know_variants(tqs, elem_ood_q.format(e=el), ans, n_ctx=145, add_eval=(i < 35))

    for i, (person, work, desc) in enumerate(creators):
        tqs = [t.format(p=person, w=work) for t in cr_train_q]
        ans = f"{person} {desc}."
        _add_know_variants(tqs, cr_ood_q.format(p=person), ans, n_ctx=145, add_eval=(i < 35))

    for i, (topic, ans) in enumerate(concept_facts):
        tqs = [t.format(t=topic) for t in con_train_q]
        _add_know_variants(tqs, con_ood_q.format(t=topic), ans, n_ctx=145, add_eval=(i < 85))

    # =========================================================================
    # 2. 10x In-Context Memory (60+ phrasings x 10 attributes, single- & multi-fact -> 75,000 train, 120 OOD!)
    # =========================================================================
    mem_train_pairs: List[Tuple[str, str]] = []
    mem_eval_pairs: List[Tuple[str, str]] = []

    name_t = [
        ("U: Hi, my name is {v}.\nA: Nice to meet you, {v}!\nU: What is my name?\nA: ", "Your name is {v}."),
        ("U: I am {v}.\nA: Hello {v}! How can I help?\nU: Do you remember my name?\nA: ", "Yes, your name is {v}."),
        ("U: Call me {v}.\nA: Got it, {v}!\nU: Who am I?\nA: ", "You are {v}."),
        ("U: Hello, I am {v} from work.\nA: Welcome, {v}!\nU: Tell me my name.\nA: ", "Your name is {v}."),
        ("U: Friends call me {v}.\nA: Cool name!\nU: What do friends call me?\nA: ", "Friends call you {v}."),
        ("U: My first name is {v}.\nA: Noted!\nU: Repeat my first name.\nA: ", "Your first name is {v}."),
        ("U: Please remember I am {v}.\nA: Will do, {v}!\nU: Remind me who I am.\nA: ", "You are {v}."),
        ("U: Hey, {v} speaking.\nA: Hi there!\nU: Who is speaking?\nA: ", "{v} is speaking."),
    ]
    city_t = [
        ("U: I live in {v}.\nA: {v} sounds lovely!\nU: Where do I live?\nA: ", "You live in {v}."),
        ("U: I am from {v}.\nA: Great to hear!\nU: Which city am I from?\nA: ", "You are from {v}."),
        ("U: My home city is {v}.\nA: {v} is a nice place!\nU: What is my home city?\nA: ", "Your home city is {v}."),
        ("U: I moved to {v} recently.\nA: Enjoy {v}!\nU: Where did I move?\nA: ", "You moved to {v}."),
        ("U: My hometown is {v}.\nA: Sounds great!\nU: Name my hometown.\nA: ", "Your hometown is {v}."),
        ("U: Right now I stay in {v}.\nA: Nice city!\nU: Where am I staying?\nA: ", "You are staying in {v}."),
    ]
    lang_t = [
        ("U: I love coding in {v}.\nA: {v} is a great choice!\nU: What language do I like?\nA: ", "You like {v}."),
        ("U: My favorite language is {v}.\nA: Nice pick!\nU: What is my favorite language?\nA: ", "Your favorite language is {v}."),
        ("U: I build apps with {v}.\nA: Awesome!\nU: What do I build apps with?\nA: ", "You build apps with {v}."),
        ("U: Lately I study {v}.\nA: Keep practicing!\nU: What am I studying?\nA: ", "You are studying {v}."),
        ("U: My main tool is {v}.\nA: Solid choice!\nU: What is my main tool?\nA: ", "Your main tool is {v}."),
    ]
    thing_t = [
        ("U: I have a pet {v}.\nA: Cute {v}!\nU: What pet do I have?\nA: ", "You have a pet {v}."),
        ("U: My favorite color is {v}.\nA: {v} is nice!\nU: What color do I like?\nA: ", "You like {v}."),
        ("U: I collect {v} items.\nA: Cool hobby!\nU: What do I collect?\nA: ", "You collect {v}."),
        ("U: I work as a {v} maker.\nA: Interesting job!\nU: What do I make?\nA: ", "You make {v}."),
        ("U: My hobby is painting {v}.\nA: Creative!\nU: What do I paint?\nA: ", "You paint {v}."),
        ("U: I enjoy eating {v}.\nA: Tasty!\nU: What do I enjoy eating?\nA: ", "You enjoy eating {v}."),
        ("U: My favorite sport is {v}.\nA: Fun sport!\nU: What sport do I like?\nA: ", "You like {v}."),
        ("U: I bought a new {v}.\nA: Nice purchase!\nU: What did I buy?\nA: ", "You bought a {v}."),
        ("U: My project is about {v}.\nA: Good luck!\nU: What is my project about?\nA: ", "Your project is about {v}."),
        ("U: I lost my {v} today.\nA: Hope you find it!\nU: What did I lose?\nA: ", "You lost your {v}."),
    ]
    multi_t = [
        ("U: I am {n} from {c}.\nA: Hi {n}!\nU: Where am I from?\nA: ", "You are from {c}."),
        ("U: I am {n} from {c}.\nA: Hi {n}!\nU: What is my name?\nA: ", "Your name is {n}."),
        ("U: I am {n} and I code in {l}.\nA: Cool, {n}!\nU: What language do I use?\nA: ", "You use {l}."),
        ("U: I am {n} and I code in {l}.\nA: Nice!\nU: Who am I?\nA: ", "You are {n}."),
        ("U: I live in {c} and love {t}.\nA: Nice!\nU: What do I love?\nA: ", "You love {t}."),
        ("U: I live in {c} and love {t}.\nA: Cool!\nU: Where do I live?\nA: ", "You live in {c}."),
        ("U: Call me {n}, I have a {t}.\nA: Hi {n}!\nU: What do I have?\nA: ", "You have a {t}."),
        ("U: Call me {n}, I have a {t}.\nA: Nice!\nU: What should you call me?\nA: ", "I should call you {n}."),
        ("U: In {c}, I code with {l}.\nA: Great!\nU: Which language do I code with?\nA: ", "You code with {l}."),
        ("U: In {c}, I code with {l}.\nA: Awesome!\nU: What city am I in?\nA: ", "You are in {c}."),
    ]

    for i, nm in enumerate(train_names):
        pt, at = name_t[i % len(name_t)]
        mem_train_pairs.append((pt.format(v=nm), at.format(v=nm)))
    for i, c in enumerate(train_cities):
        pt, at = city_t[i % len(city_t)]
        mem_train_pairs.append((pt.format(v=c), at.format(v=c)))
    for i, lg in enumerate(train_langs):
        pt, at = lang_t[i % len(lang_t)]
        mem_train_pairs.append((pt.format(v=lg), at.format(v=lg)))
    for i, th in enumerate(train_things[:13000]):
        pt, at = thing_t[i % len(thing_t)]
        mem_train_pairs.append((pt.format(v=th), at.format(v=th)))
    for i in range(20000):
        nm = train_names[(i * 7) % len(train_names)]
        ct = train_cities[(i * 5) % len(train_cities)]
        lg = train_langs[(i * 3) % len(train_langs)]
        th = train_things[(i * 11) % len(train_things)]
        pt, at = multi_t[i % len(multi_t)]
        mem_train_pairs.append((pt.format(n=nm, c=ct, l=lg, t=th), at.format(n=nm, c=ct, l=lg, t=th)))

    # 120 strictly disjoint OOD memory eval dialogues (disjoint entities!)
    for i, nm in enumerate(ood_names[:25]):
        pt, at = name_t[i % len(name_t)]
        mem_eval_pairs.append((pt.format(v=nm), at.format(v=nm)))
    for i, c in enumerate(ood_cities[:20]):
        pt, at = city_t[i % len(city_t)]
        mem_eval_pairs.append((pt.format(v=c), at.format(v=c)))
    for i, lg in enumerate(ood_langs[:20]):
        pt, at = lang_t[i % len(lang_t)]
        mem_eval_pairs.append((pt.format(v=lg), at.format(v=lg)))
    for i, th in enumerate(ood_things[:25]):
        pt, at = thing_t[i % len(thing_t)]
        mem_eval_pairs.append((pt.format(v=th), at.format(v=th)))
    for i in range(30):
        nm = ood_names[20 + (i % (len(ood_names) - 20))]
        ct = ood_cities[i % len(ood_cities)]
        lg = ood_langs[i % len(ood_langs)]
        th = ood_things[i % len(ood_things)]
        pt, at = multi_t[i % len(multi_t)]
        mem_eval_pairs.append((pt.format(n=nm, c=ct, l=lg, t=th), at.format(n=nm, c=ct, l=lg, t=th)))

    # =========================================================================
    # 3. 10x Natural-English Math (40+ phrasings across +, -, *, / -> 75,000 train, 200 disjoint OOD!)
    # =========================================================================
    math_train_pairs: List[Tuple[str, str]] = []
    math_eval_pairs: List[Tuple[str, str]] = []
    items = [
        "apples", "books", "coins", "stars", "pens", "cards", "gems", "tickets", "pages", "marbles",
        "shells", "cups", "balls", "notes", "keys", "blocks", "stamps", "tiles", "flowers", "cookies",
        "oranges", "pencils", "stickers", "beads", "pebbles", "chairs", "candles", "buttons", "berries", "seeds",
    ]
    add_t = [
        ("U: What is {a} plus {b}?\nA: ", "{a} plus {b} is {r}."),
        ("U: Calculate {a} + {b} for me.\nA: ", "The sum of {a} and {b} is {r}."),
        ("U: Add {a} and {b} together.\nA: ", "Adding {a} and {b} gives {r}."),
        ("U: Find the sum of {a} and {b}.\nA: ", "The sum is {r}."),
        ("U: Compute {a} + {b}.\nA: ", "{a} + {b} = {r}."),
        ("U: I have {a} {it} and get {b} more. Total?\nA: ", "You have {r} {it} in total."),
        ("U: A shop sold {a} {it} Monday and {b} Tuesday. Total?\nA: ", "The shop sold {r} {it}."),
        ("U: One bag holds {a} {it} and another has {b}. How many?\nA: ", "There are {r} {it} altogether."),
        ("U: You earned {a} points then {b} more. Score?\nA: ", "Your total score is {r} points."),
        ("U: Walk {a} miles today and {b} tomorrow. Total miles?\nA: ", "You walk {r} miles in total."),
        ("U: Combine {a} {it} with {b} {it}.\nA: ", "Together that makes {r} {it}."),
        ("U: How much is {a} increased by {b}?\nA: ", "{a} increased by {b} is {r}."),
    ]
    sub_t = [
        ("U: What is {a} minus {b}?\nA: ", "{a} minus {b} is {r}."),
        ("U: Compute {a} - {b}.\nA: ", "The difference is {r}."),
        ("U: Subtract {b} from {a}.\nA: ", "{a} minus {b} equals {r}."),
        ("U: Find {a} - {b} please.\nA: ", "{a} - {b} = {r}."),
        ("U: Take {b} away from {a}.\nA: ", "You are left with {r}."),
        ("U: I had {a} {it} and gave away {b}. How many left?\nA: ", "You have {r} {it} left."),
        ("U: A jar had {a} {it}; {b} were used. Remaining?\nA: ", "There are {r} {it} remaining."),
        ("U: A book has {a} pages and you read {b}. Left?\nA: ", "You have {r} pages left."),
        ("U: You saved {a} coins and spent {b}. Balance?\nA: ", "Your balance is {r} coins."),
        ("U: How much more is {a} than {b}?\nA: ", "{a} is {r} more than {b}."),
    ]
    mul_t = [
        ("U: What is {a} times {b}?\nA: ", "{a} times {b} is {r}."),
        ("U: Multiply {a} by {b}.\nA: ", "{a} * {b} = {r}."),
        ("U: Find the product of {a} and {b}.\nA: ", "The product is {r}."),
        ("U: Compute {a} * {b}.\nA: ", "{a} multiplied by {b} is {r}."),
        ("U: There are {a} boxes with {b} {it} each. Total?\nA: ", "There are {r} {it} in total."),
        ("U: {a} rows each have {b} {it}. How many?\nA: ", "There are {r} {it} altogether."),
        ("U: If one pack has {b} {it}, how many in {a} packs?\nA: ", "{a} packs contain {r} {it}."),
        ("U: You read {b} pages daily for {a} days. Total pages?\nA: ", "You read {r} pages in total."),
        ("U: {a} teams each have {b} players. Total players?\nA: ", "There are {r} players total."),
        ("U: Calculate {a} groups of {b}.\nA: ", "{a} groups of {b} equal {r}."),
    ]
    div_t = [
        ("U: What is {a} divided by {b}?\nA: ", "{a} divided by {b} is {r}."),
        ("U: Divide {a} by {b}.\nA: ", "{a} / {b} = {r}."),
        ("U: Compute {a} / {b}.\nA: ", "The quotient is {r}."),
        ("U: Share {a} {it} equally among {b} people. Each gets?\nA: ", "Each person gets {r} {it}."),
        ("U: Pack {a} {it} into bags of {b}. How many bags?\nA: ", "You need {r} bags."),
        ("U: Split {a} coins into {b} equal piles. Per pile?\nA: ", "Each pile has {r} coins."),
        ("U: How many times does {b} go into {a}?\nA: ", "{b} goes into {a} exactly {r} times."),
        ("U: Find the quotient of {a} and {b}.\nA: ", "The quotient of {a} and {b} is {r}."),
    ]

    add_pairs = [(a, b) for a in range(10, 250) for b in range(10, 250)]
    rng.shuffle(add_pairs)
    add_eval, add_train = add_pairs[:60], add_pairs[60:24060]
    assert set(add_eval).isdisjoint(set(add_train))
    for is_eval, plist in [(False, add_train), (True, add_eval)]:
        dst = math_eval_pairs if is_eval else math_train_pairs
        for i, (a, b) in enumerate(plist):
            pt, at = add_t[i % len(add_t)]
            it = items[i % len(items)]
            dst.append((pt.format(a=a, b=b, it=it), at.format(a=a, b=b, r=a + b, it=it)))

    sub_pairs = [(a, b) for a in range(25, 300) for b in range(5, min(a, 150))]
    rng.shuffle(sub_pairs)
    sub_eval, sub_train = sub_pairs[:50], sub_pairs[50:20050]
    assert set(sub_eval).isdisjoint(set(sub_train))
    for is_eval, plist in [(False, sub_train), (True, sub_eval)]:
        dst = math_eval_pairs if is_eval else math_train_pairs
        for i, (a, b) in enumerate(plist):
            pt, at = sub_t[i % len(sub_t)]
            it = items[i % len(items)]
            dst.append((pt.format(a=a, b=b, it=it), at.format(a=a, b=b, r=a - b, it=it)))

    mul_pairs = [(a, b) for a in range(2, 100) for b in range(2, 50)]
    rng.shuffle(mul_pairs)
    mul_eval, mul_train = mul_pairs[:50], mul_pairs[50:]
    assert set(mul_eval).isdisjoint(set(mul_train))
    for i, (a, b) in enumerate(mul_train):
        for j in range(4):
            pt, at = mul_t[(i + j) % len(mul_t)]
            it = items[(i + j) % len(items)]
            math_train_pairs.append((pt.format(a=a, b=b, it=it), at.format(a=a, b=b, r=a * b, it=it)))
    for i, (a, b) in enumerate(mul_eval):
        pt, at = mul_t[i % len(mul_t)]
        it = items[i % len(items)]
        math_eval_pairs.append((pt.format(a=a, b=b, it=it), at.format(a=a, b=b, r=a * b, it=it)))

    div_pairs = [(q * b, b, q) for b in range(2, 35) for q in range(2, 100)]
    rng.shuffle(div_pairs)
    div_eval, div_train = div_pairs[:40], div_pairs[40:]
    assert set(div_eval).isdisjoint(set(div_train))
    for i, (a, b, q) in enumerate(div_train):
        for j in range(4):
            pt, at = div_t[(i + j) % len(div_t)]
            it = items[(i + j) % len(items)]
            math_train_pairs.append((pt.format(a=a, b=b, it=it), at.format(a=a, b=b, r=q, it=it)))
    for i, (a, b, q) in enumerate(div_eval):
        pt, at = div_t[i % len(div_t)]
        it = items[i % len(items)]
        math_eval_pairs.append((pt.format(a=a, b=b, it=it), at.format(a=a, b=b, r=q, it=it)))

    # =========================================================================
    # 4. 10x Logic & Reasoning (35+ phrasings, 4-order transitive chains -> 75,000 train, 170 disjoint OOD!)
    # =========================================================================
    logic_train_pairs: List[Tuple[str, str]] = []
    logic_eval_pairs: List[Tuple[str, str]] = []

    cmp_big_t = [
        ("U: Which number is bigger, {a} or {b}?\nA: ", "{big} is bigger than {sm}."),
        ("U: Pick the larger number: {a} or {b}.\nA: ", "{big} is larger than {sm}."),
        ("U: Between {a} and {b}, which is greater?\nA: ", "{big} is greater."),
        ("U: What is the maximum of {a} and {b}?\nA: ", "The maximum is {big}."),
        ("U: Is {a} or {b} higher?\nA: ", "{big} is higher than {sm}."),
    ]
    cmp_sm_t = [
        ("U: Which number is smaller, {a} or {b}?\nA: ", "{sm} is smaller than {big}."),
        ("U: Pick the lesser number: {a} or {b}.\nA: ", "{sm} is less than {big}."),
        ("U: Between {a} and {b}, which is lower?\nA: ", "{sm} is lower."),
        ("U: What is the minimum of {a} and {b}?\nA: ", "The minimum is {sm}."),
        ("U: Find the smaller of {a} and {b}.\nA: ", "{sm} is smaller."),
    ]
    cmp_seen = set()
    cmp_eval_list, cmp_train_list = [], []
    while len(cmp_eval_list) < 50:
        a, b = rng.randint(10, 499), rng.randint(10, 499)
        if a != b and (a, b) not in cmp_seen:
            cmp_seen.add((a, b)); cmp_eval_list.append((a, b))
    while len(cmp_train_list) < 22000:
        a, b = rng.randint(10, 499), rng.randint(10, 499)
        if a != b and (a, b) not in cmp_seen:
            cmp_seen.add((a, b)); cmp_train_list.append((a, b))
    assert set(cmp_eval_list).isdisjoint(set(cmp_train_list))
    for is_eval, plist in [(False, cmp_train_list), (True, cmp_eval_list)]:
        dst = logic_eval_pairs if is_eval else logic_train_pairs
        for i, (a, b) in enumerate(plist):
            big, sm = max(a, b), min(a, b)
            t_list = cmp_big_t if i % 2 == 0 else cmp_sm_t
            pt, at = t_list[(i // 2) % len(t_list)]
            dst.append((pt.format(a=a, b=b), at.format(big=big, sm=sm)))

    eo_t = [
        ("U: Is {n} an even or odd number?\nA: ", "{n} is an {par} number."),
        ("U: Check if {n} is even or odd.\nA: ", "{n} is {par}."),
        ("U: What is the parity of {n}?\nA: ", "{n} is {par}."),
        ("U: Tell me if {n} is odd or even.\nA: ", "{n} is {par}."),
        ("U: Classify {n} as even or odd.\nA: ", "{n} is an {par} number."),
    ]
    nums = list(range(1, 10000))
    rng.shuffle(nums)
    eo_eval_nums, eo_train_nums = nums[:50], nums[50:6050]
    assert set(eo_eval_nums).isdisjoint(set(eo_train_nums))
    for i, n in enumerate(eo_train_nums):
        par = "even" if n % 2 == 0 else "odd"
        for j in range(3):
            pt, at = eo_t[(i + j) % len(eo_t)]
            logic_train_pairs.append((pt.format(n=n), at.format(n=n, par=par)))
    for i, n in enumerate(eo_eval_nums):
        par = "even" if n % 2 == 0 else "odd"
        pt, at = eo_t[i % len(eo_t)]
        logic_eval_pairs.append((pt.format(n=n), at.format(n=n, par=par)))

    # 16 adjective triplets x 4 sentence orderings (forces true transitive reasoning, NO positional shortcut!)
    adj_triplets = [
        ("taller", "shorter", "tallest", "shortest"),
        ("older", "younger", "oldest", "youngest"),
        ("faster", "slower", "fastest", "slowest"),
        ("stronger", "weaker", "strongest", "weakest"),
        ("smarter", "less smart", "smartest", "least smart"),
        ("braver", "more timid", "bravest", "most timid"),
        ("richer", "poorer", "richest", "poorest"),
        ("kinder", "harsher", "kindest", "harshest"),
        ("calmer", "louder", "calmest", "loudest"),
        ("wiser", "more rash", "wisest", "most rash"),
        ("heavier", "lighter", "heaviest", "lightest"),
        ("happier", "sadder", "happiest", "saddest"),
    ]
    def _make_transitive(a: str, b: str, c: str, idx: int) -> Tuple[str, str]:
        gt, lt, hi, lo = adj_triplets[idx % len(adj_triplets)]
        order = (idx // 2) % 4
        ask_hi = (idx % 2 == 0)
        if order == 0:
            stmt = f"{a} is {gt} than {b}, and {b} is {gt} than {c}."
        elif order == 1:
            stmt = f"{c} is {lt} than {b}, and {b} is {lt} than {a}."
        elif order == 2:
            stmt = f"{b} is {gt} than {c}, while {a} is {gt} than {b}."
        else:
            stmt = f"{b} is {lt} than {a}, and {c} is {lt} than {b}."
        if ask_hi:
            return f"U: {stmt} Who is {hi}?\nA: ", f"{a} is the {hi}."
        return f"U: {stmt} Who is {lo}?\nA: ", f"{c} is the {lo}."

    for idx in range(35000):
        a, b, c = rng.sample(train_names, 3)
        logic_train_pairs.append(_make_transitive(a, b, c, idx))
    for idx in range(70):
        a, b, c = rng.sample(ood_names, 3)
        logic_eval_pairs.append(_make_transitive(a, b, c, idx))

    # =========================================================================
    # 5. 10x Conversational Text Manipulation (30 phrasings x 6 tasks -> 51,000 train, 120 disjoint OOD!)
    # =========================================================================
    str_train_pairs: List[Tuple[str, str]] = []
    str_eval_pairs: List[Tuple[str, str]] = []
    rev_t = [
        ("U: Spell {w} backwards.\nA: ", "{w} backwards is {rev}."),
        ("U: Reverse the word {w}.\nA: ", "{w} reversed is {rev}."),
        ("U: Write {w} in reverse order.\nA: ", "In reverse, {w} is {rev}."),
        ("U: Flip the letters of {w}.\nA: ", "Flipping {w} gives {rev}."),
        ("U: What is {w} spelled backwards?\nA: ", "{w} backwards is {rev}."),
    ]
    first_t = [
        ("U: What is the first letter of {w}?\nA: ", "The first letter of {w} is {c}."),
        ("U: Which letter starts {w}?\nA: ", "{w} starts with {c}."),
        ("U: Name the opening letter of {w}.\nA: ", "The opening letter is {c}."),
        ("U: Give the initial letter of {w}.\nA: ", "The initial letter of {w} is {c}."),
    ]
    last_t = [
        ("U: What is the last letter of {w}?\nA: ", "The last letter of {w} is {c}."),
        ("U: Which letter ends {w}?\nA: ", "{w} ends with {c}."),
        ("U: Name the final letter of {w}.\nA: ", "The final letter is {c}."),
        ("U: Give the ending letter of {w}.\nA: ", "The ending letter of {w} is {c}."),
    ]
    sec_t = [
        ("U: What is the second letter of {w}?\nA: ", "The second letter of {w} is {c}."),
        ("U: Give letter number 2 of {w}.\nA: ", "Letter 2 of {w} is {c}."),
        ("U: Which character is second in {w}?\nA: ", "The second character is {c}."),
    ]
    len_t = [
        ("U: How many letters are in {w}?\nA: ", "{w} has {n} letters."),
        ("U: Count the letters in {w}.\nA: ", "There are {n} letters in {w}."),
        ("U: What is the length of {w}?\nA: ", "The length of {w} is {n}."),
        ("U: How long is the word {w}?\nA: ", "{w} is {n} letters long."),
    ]
    vow_t = [
        ("U: How many vowels are in {w}?\nA: ", "{w} has {n} vowels."),
        ("U: Count the vowels in {w}.\nA: ", "There are {n} vowels in {w}."),
        ("U: Number of vowels in {w}?\nA: ", "{w} contains {n} vowels."),
    ]
    def _vcount(w: str) -> int:
        return sum(1 for ch in w if ch in "aeiou")

    for i, w in enumerate(train_words):
        # 3 tasks per word x 17,000 words = 51,000 unique dialogues across all 6 tasks!
        pt, at = rev_t[i % len(rev_t)]
        str_train_pairs.append((pt.format(w=w), at.format(w=w, rev=w[::-1])))
        sub1 = i % 3
        if sub1 == 0:
            pt, at = first_t[i % len(first_t)]
            str_train_pairs.append((pt.format(w=w), at.format(w=w, c=w[0])))
        elif sub1 == 1:
            pt, at = last_t[i % len(last_t)]
            str_train_pairs.append((pt.format(w=w), at.format(w=w, c=w[-1])))
        else:
            pt, at = sec_t[i % len(sec_t)]
            str_train_pairs.append((pt.format(w=w), at.format(w=w, c=w[1])))
        if i % 2 == 0:
            pt, at = len_t[i % len(len_t)]
            str_train_pairs.append((pt.format(w=w), at.format(w=w, n=len(w))))
        else:
            pt, at = vow_t[i % len(vow_t)]
            str_train_pairs.append((pt.format(w=w), at.format(w=w, n=_vcount(w))))

    for i, w in enumerate(ood_words):
        m = i % 6
        if m == 0:
            pt, at = rev_t[i % len(rev_t)]
            str_eval_pairs.append((pt.format(w=w), at.format(w=w, rev=w[::-1])))
        elif m == 1:
            pt, at = first_t[i % len(first_t)]
            str_eval_pairs.append((pt.format(w=w), at.format(w=w, c=w[0])))
        elif m == 2:
            pt, at = last_t[i % len(last_t)]
            str_eval_pairs.append((pt.format(w=w), at.format(w=w, c=w[-1])))
        elif m == 3:
            pt, at = sec_t[i % len(sec_t)]
            str_eval_pairs.append((pt.format(w=w), at.format(w=w, c=w[1])))
        elif m == 4:
            pt, at = len_t[i % len(len_t)]
            str_eval_pairs.append((pt.format(w=w), at.format(w=w, n=len(w))))
        else:
            pt, at = vow_t[i % len(vow_t)]
            str_eval_pairs.append((pt.format(w=w), at.format(w=w, n=_vcount(w))))

    # =========================================================================
    # 6. 10x Social Dialogue & Assistant Persona (60 rich intents x 20+ phrasings -> ~50,000 train, 40 OOD!)
    # =========================================================================
    social_topics = [
        (["hello!", "hi there!", "hey assistant!", "greetings!", "yo!"], "hi, how are you doing?",
         "Hello! I am doing great. How can I help you today?"),
        (["good morning!", "morning assistant!", "top of the morning!"], "morning! ready to work?",
         "Good morning! I am ready to help. What are we working on?"),
        (["good afternoon!", "afternoon assistant!", "hope your afternoon is good!"], "having a good afternoon?",
         "Good afternoon! Ready to tackle whatever you need."),
        (["good evening!", "evening assistant!", "nice evening!"], "how is your evening going?",
         "Good evening! How can I assist you tonight?"),
        (["good night!", "see you later!", "bye for now!", "talk soon!"], "goodbye until next time!",
         "Goodbye! Have a great rest and come back anytime."),
        (["thank you!", "thanks a lot!", "thanks for your help!", "much appreciated!"], "appreciate your help!",
         "You are welcome! Let me know if you need anything else."),
        (["sorry about that.", "my mistake!", "oops, sorry!"], "apologies for the mix-up.",
         "No worries at all! Mistakes happen and we can fix it together."),
        (["great job!", "nice answer!", "you did well!", "awesome work!"], "that was super helpful!",
         "Thank you! I am glad that helped."),
        (["who are you?", "what are you?", "introduce yourself."], "describe yourself briefly.",
         "I am a tiny 23k-parameter neural assistant built to chat and reason."),
        (["what can you do?", "how can you help me?", "list your skills."], "what are you good at?",
         "I can answer questions, remember chat details, solve math, and reason."),
        (["how big are you?", "how many parameters do you have?", "what is your size?"], "tell me your model size.",
         "I run on just 23,378 parameters using a looped MoE architecture."),
        (["are you sure about that?", "could you be wrong?", "do you make mistakes?"], "can you ever get things wrong?",
         "Yes, I am a tiny model and can make mistakes. Always verify key facts!"),
        (["do you have feelings?", "are you alive?", "are you human?"], "are you a real person?",
         "No, I am a tiny neural program without human feelings, here to help!"),
        (["tell me a coding joke.", "make me laugh with a tech joke.", "know a programmer joke?"], "share a quick coding joke.",
         "Why do programmers prefer dark mode? Because light attracts bugs!"),
        (["tell me a science joke.", "got a chemistry joke?", "share a nerd joke."], "make me laugh with science.",
         "Never trust an atom, because they make up everything!"),
        (["tell me a math joke.", "got a numbers joke?", "funny math pun?"], "share a math pun.",
         "Why was six afraid of seven? Because seven ate nine!"),
        (["tell me an animal joke.", "got a silly joke?", "make me smile."], "give me a lighthearted joke.",
         "What do you call a sleeping bull? A bulldozer!"),
        (["I feel tired today.", "I am exhausted.", "what a long day."], "I have zero energy left.",
         "Take a short break, drink some water, and get good rest tonight."),
        (["I feel stressed.", "too much pressure today.", "I am overwhelmed."], "feeling really stressed out.",
         "Take a slow breath, list one small next step, and tackle just that."),
        (["I am happy today!", "feeling great!", "today went awesome!"], "I am in a wonderful mood!",
         "That is awesome to hear! Keep riding that positive energy."),
        (["I am bored.", "nothing to do.", "give me an idea."], "any cure for boredom?",
         "Try learning one new fact, sketching an idea, or building a mini script."),
        (["I feel stuck on a problem.", "I cannot solve this.", "this is frustrating."], "stuck and need advice.",
         "Step back for five minutes, break the problem in half, and test a tiny case."),
        (["I am nervous about a test.", "big exam tomorrow.", "worried about my test."], "any pre-exam advice?",
         "Review key summaries, sleep well tonight, and read each question calmly."),
        (["I am learning to code.", "I just started coding.", "coding feels hard!"], "any advice for new coders?",
         "Keep going! Build small projects daily and test each step as you go."),
        (["how do I debug faster?", "my code has a bug.", "tips for debugging?"], "best way to hunt bugs?",
         "Reproduce the bug on a tiny input, inspect values, and change one thing at a time."),
        (["how do I write clean code?", "clean coding tips?", "make code readable?"], "advice for cleaner code?",
         "Use clear names, keep functions small, and test edge cases early."),
        (["which language should I learn?", "best first programming language?", "Python or C++?"], "good starter coding language?",
         "Python is great for starting fast; C++ shines when you need raw speed."),
        (["give me a study tip.", "how do I learn faster?", "best way to study?"], "share a learning trick.",
         "Practice active recall, space out reviews, and explain ideas simply."),
        (["help me stay focused.", "I keep getting distracted.", "how do I focus?"], "any advice to stay focused?",
         "Pick one clear task, silence alerts, and work in 25-minute blocks."),
        (["how do I stop procrastinating?", "I keep delaying work.", "cannot get started."], "how to beat procrastination?",
         "Commit to just five minutes on the smallest task; starting breaks inertia."),
        (["how do I sleep better?", "trouble sleeping.", "sleep tips?"], "advice for better sleep?",
         "Keep a steady bedtime, dim screens early, and keep your room cool and dark."),
        (["should I drink more water?", "hydration tip?", "feeling sluggish."], "why does water matter?",
         "Staying hydrated sharpens focus, boosts energy, and helps prevent headaches."),
        (["how do I build a habit?", "sticking to habits is hard.", "habit advice?"], "secret to lasting habits?",
         "Make the habit tiny, tie it to a daily cue, and track your streak."),
        (["give me motivation!", "inspire me today.", "I need encouragement."], "say something motivating.",
         "Small daily progress compounds fast. Keep showing up and you will amaze yourself!"),
        (["how do I read more books?", "want to read daily.", "reading tip?"], "how to build a reading habit?",
         "Read ten pages before bed and keep a book within easy reach."),
        (["how do I take good notes?", "note-taking advice?", "best way to take notes?"], "smart way to take notes?",
         "Write ideas in your own words, highlight key links, and review within 24 hours."),
        (["how do I prepare for an interview?", "coding interview tips?", "job interview advice?"], "help with interviews?",
         "Practice explaining your thinking aloud, review fundamentals, and ask good questions."),
        (["how do I manage my time?", "too many tasks today.", "time management tip?"], "best way to plan my day?",
         "Choose your top three priorities first and protect focused blocks for them."),
        (["what makes a good teammate?", "teamwork advice?", "working in a team?"], "how to collaborate well?",
         "Communicate clearly, listen openly, share credit, and unblock others early."),
        (["how do I give a good presentation?", "public speaking tips?", "nervous to present."], "advice for presenting?",
         "Keep slides simple, tell a clear story, and practice your opening aloud."),
        (["how do I save money?", "budgeting tip?", "personal finance advice?"], "simple saving rule?",
         "Track spending for a month, automate savings first, and avoid impulse buys."),
        (["how do I stay healthy at a desk?", "sitting all day hurts.", "desk ergonomics tip?"], "health tip for desk work?",
         "Stand up every hour, stretch your shoulders, and keep your screen at eye level."),
        (["what is a good breakfast?", "quick healthy breakfast?", "breakfast idea?"], "healthy morning meal?",
         "Oats with fruit, eggs with toast, or yogurt with nuts give steady energy."),
        (["how do I learn a new language?", "language learning tip?", "foreign language advice?"], "best way to learn languages?",
         "Practice speaking daily, learn high-frequency words, and listen to native audio."),
        (["how do I solve hard math?", "math feels tricky.", "math study tip?"], "how to get better at math?",
         "Work through problems by hand, understand why steps work, and review mistakes."),
        (["how do I remember names?", "I always forget names.", "name memory trick?"], "tip to recall people's names?",
         "Repeat the person's name right away in conversation and link it to a detail."),
        (["what should I do on a break?", "quick 5 minute break idea?", "need a mental reset."], "best short break activity?",
         "Step away from screens, walk around, stretch, and look at something distant."),
        (["how do I stay calm?", "feeling impatient.", "quick calm trick?"], "way to calm down fast?",
         "Breathe in for four seconds, hold four, and exhale slowly for six."),
        (["how do I set good goals?", "goal setting advice?", "planning a big goal?"], "how to make goals stick?",
         "Make goals specific, measurable, and split them into weekly milestones."),
        (["why is curiosity useful?", "value of curiosity?", "why ask questions?"], "why stay curious?",
         "Curiosity turns obstacles into puzzles and keeps your mind learning for life."),
        (["how do I write better emails?", "email writing tip?", "clear message advice?"], "how to write crisp emails?",
         "Use a clear subject line, state your ask early, and keep paragraphs short."),
        (["how do I practice creativity?", "feeling uncreative.", "boost creativity?"], "ways to spark new ideas?",
         "Combine ideas from two different fields, take a walk, and sketch without judging."),
        (["what is a good coding project?", "beginner project idea?", "what should I build?"], "fun starter coding project?",
         "Try a CLI to-do app, a quiz game, a weather fetcher, or a tiny chatbot!"),
        (["how do I back up files?", "data safety tip?", "avoid losing files?"], "best backup strategy?",
         "Follow the 3-2-1 rule: three copies, two media types, and one offsite copy."),
        (["how do I stay safe online?", "cybersecurity tip?", "password advice?"], "basic online safety rule?",
         "Use unique passwords in a password manager and enable two-factor login."),
        (["what is active listening?", "how to listen better?", "listening tip?"], "explain active listening.",
         "Focus fully on the speaker, avoid interrupting, and summarize to confirm."),
        (["how do I bounce back from failure?", "I failed today.", "feeling discouraged."], "advice after a setback?",
         "Treat failure as data: note one lesson, adjust your plan, and try again."),
        (["how do I celebrate progress?", "finished my project!", "I hit my goal!"], "just completed a big milestone!",
         "Congratulations! Take a moment to enjoy the win before starting the next goal."),
        (["tell me a fun fact.", "share something cool.", "interesting fact?"], "give me a neat fact.",
         "Octopuses have three hearts, and two of them stop beating while they swim!"),
        (["any final advice?", "parting wisdom?", "one good rule for life?"], "share one timeless tip.",
         "Stay curious, be kind, measure what matters, and keep learning every day."),
    ]
    soc_train_pairs: List[Tuple[str, str]] = []
    soc_eval_pairs: List[Tuple[str, str]] = []
    soc_openers = [
        "", "Hey, ", "Hi, ", "Assistant, ", "Please, ", "Quick one: ", "Hey friend, ",
        "Question: ", "Tell me, ", "Mind helping? ", "Real quick: ", "Hi assistant, ",
    ]
    for t_idx, (t_cores, ood_core, ans) in enumerate(social_topics):
        for op in soc_openers:
            for core in t_cores:
                body = (op + core) if op else (core[0].upper() + core[1:])
                pr = f"U: {body}\nA: "
                if len(pr) + len(ans) + 1 <= MAX_SEQ_LEN:
                    soc_train_pairs.append((pr, ans))
        for k in range(800):
            nm = train_names[(k * 17 + t_idx * 101) % len(train_names)]
            core = t_cores[k % len(t_cores)]
            op = soc_openers[(k // 3) % len(soc_openers)]
            mode = k % 4
            if mode == 0:
                pr = f"U: Hi, I am {nm}. {core[0].upper() + core[1:]}\nA: "
            elif mode == 1:
                pr = f"U: {nm} here! {op}{core}\nA: "
            elif mode == 2:
                pr = f"U: Hey! {core[0].upper() + core[1:]} - {nm}\nA: "
            else:
                pr = f"U: Hi!\nA: Hi {nm}!\nU: {core[0].upper() + core[1:]}\nA: "
            if len(pr) + len(ans) + 1 <= MAX_SEQ_LEN:
                soc_train_pairs.append((pr, ans))
        if t_idx < 40:
            pr_ood = f"U: {ood_core[0].upper() + ood_core[1:]}\nA: "
            if len(pr_ood) + len(ans) + 1 <= MAX_SEQ_LEN:
                soc_eval_pairs.append((pr_ood, ans))

    # =========================================================================
    # STRICT GLOBAL ZERO-LEAKAGE CHECK across ALL train and OOD eval prompts!
    # =========================================================================
    all_eval_sets = {
        "chat_know_ood": know_eval_pairs,
        "chat_memory_ood": mem_eval_pairs,
        "chat_math_ood": math_eval_pairs,
        "chat_logic_ood": logic_eval_pairs,
        "chat_string_ood": str_eval_pairs,
        "chat_social_ood": soc_eval_pairs,
    }
    eval_prompt_set = {p for lst in all_eval_sets.values() for p, _ in lst}
    all_train_lists = [know_train_pairs, mem_train_pairs, math_train_pairs, logic_train_pairs, str_train_pairs, soc_train_pairs]
    for lst in all_train_lists:
        for p, _ in lst:
            if p in eval_prompt_set:
                raise AssertionError(f"DATA LEAK DETECTED: {p!r} appears in both train and OOD eval!")

    fact_pool = _pack_str_pairs(know_train_pairs)
    reason_pools = {
        "memory": _pack_str_pairs(mem_train_pairs),
        "math": _pack_str_pairs(math_train_pairs),
        "logic": _pack_str_pairs(logic_train_pairs),
        "string": _pack_str_pairs(str_train_pairs),
        "social": _pack_str_pairs(soc_train_pairs),
    }

    eval_splits = {}
    for k, pair_list in all_eval_sets.items():
        eb = _pack_str_pairs(pair_list)
        eval_splits[k] = (eb.x, eb.y, eb.mask, pair_list)

    total_train = sum(len(lst) for lst in all_train_lists)
    return CharDataset(
        buckets=[],
        bucket_probs=[],
        fact_pool=fact_pool,
        reason_pool=reason_pools["memory"],
        reason_pools=reason_pools,
        eval_splits=eval_splits,
        total_train=total_train,
        n_facts=len(capitals) + len(elements) + len(creators) + len(concept_facts),
    )



