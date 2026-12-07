"""
08_augment_gov.py — EDA Data Augmentation for GOV sentences

WHY THIS EXISTS:
  GOV has only 132 training samples (11.2% of training set).
  That's too few for stable learning — one wrong prediction = ±0.035 F1.
  This script applies Easy Data Augmentation (EDA) to generate synthetic
  GOV variants, targeting ~300 total GOV training samples.

WHAT IT DOES:
  1. Loads sentences_labelled_v3.csv (1680 sentences)
  2. Filters GOV sentences (190 total)
  3. Applies 3 EDA operations to each GOV sentence:
       SR — Synonym Replacement (protects GOV keywords)
       RS — Random Swap (swaps adjacent word pairs)
       RD — Random Deletion (drops words with low probability)
  4. Generates N_AUG augmented variants per GOV sentence
  5. Saves merged dataset as sentences_labelled_v3_aug.csv

NEXT STEPS AFTER RUNNING:
  Update INPUT_FILE in 05_tokenize_embed_v2.py:
    INPUT_FILE = 'fyp_green_classifier/data/labelled/sentences_labelled_v3_aug.csv'
  Then retrain: 05 → 06 → 07

EDA reference: Wei & Zou, 2019 — "EDA: Easy Data Augmentation Techniques
for Boosting Performance on Text Classification Tasks"
"""

import pandas as pd
import numpy as np
import random
import re
import os

# ── Paths ──────────────────────────────────────────────────────────────────────
INPUT_FILE  = 'fyp_green_classifier/data/labelled/sentences_labelled_v3.csv'
OUTPUT_FILE = 'fyp_green_classifier/data/labelled/sentences_labelled_v3_aug.csv'

# ── EDA Hyperparameters ────────────────────────────────────────────────────────
N_AUG       = 2       # augmented variants per GOV sentence (132 × 2 = 264 new)
ALPHA_SR    = 0.15    # fraction of words to replace with synonyms
ALPHA_RS    = 0.15    # fraction of word pairs to swap
P_RD        = 0.10    # probability of deleting each word
RANDOM_SEED = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ══════════════════════════════════════════════════════════════════
# GOV KEYWORD PROTECTION LIST
# These words carry the GOV signal — NEVER replace or delete them.
# Synonym replacement and deletion will skip any word in this set.
# ══════════════════════════════════════════════════════════════════
GOV_PROTECTED_KEYWORDS = {
    # Compliance/regulation core
    'compliance', 'comply', 'complying', 'complied',
    'regulation', 'regulatory', 'regulate', 'regulated',
    'legislation', 'legislative', 'legal', 'legally',
    'statutory', 'statute', 'enforcement', 'enforce',
    'act', 'acts',

    # SOP / procedure
    'sop', 'standard operating procedure', 'procedure', 'procedures',
    'protocol', 'protocols', 'guideline', 'guidelines',
    'policy', 'policies', 'framework', 'frameworks',
    'requirement', 'requirements', 'required',

    # Governance / audit
    'governance', 'audit', 'auditing', 'audited',
    'verification', 'verify', 'verified',
    'certification', 'certify', 'certified',
    'iso', 'inspection', 'inspect', 'inspected',
    'accountability', 'accountable',
    'transparency', 'transparent',
    'integrity', 'ethics', 'ethical',

    # Permit / PTW
    'permit', 'ptw', 'permit to work',

    # Reporting
    'reporting', 'report', 'reported', 'submitting', 'submitted',
    'documented', 'documentation', 'record', 'records',

    # Environmental regulation
    'environmental quality act', 'eqa', 'osha', 'dosh',
    'clean air regulation', 'ndwqs', 'ms', 'malaysian standard',

    # SOP phrases
    'in accordance', 'according', 'as per', 'based on',
    'batch record', 'production sop', 'packaging sop',
    'work instruction', 'assembly sheet',

    # Quality / management
    'quality management', 'quality assurance', 'management system',
    'non conformance', 'non-conformance', 'corrective', 'preventive',
}

# ══════════════════════════════════════════════════════════════════
# BUILT-IN SYNONYM MAP
# Hand-crafted for common non-keyword words in NOSS/eMASCO GOV
# sentences. Used as primary source; WordNet used if available.
# Keys are word stems that commonly appear in GOV sentences.
# Only safe, meaning-preserving synonyms are included.
# ══════════════════════════════════════════════════════════════════
SYNONYM_MAP = {
    # Action verbs (non-keyword)
    'identified'   : ['determined', 'established', 'recognised', 'confirmed'],
    'determined'   : ['identified', 'established', 'confirmed', 'ascertained'],
    'confirmed'    : ['verified', 'validated', 'established', 'identified'],
    'verified'     : ['confirmed', 'validated', 'checked', 'established'],
    'validated'    : ['verified', 'confirmed', 'approved', 'established'],
    'checked'      : ['verified', 'confirmed', 'reviewed', 'inspected'],
    'reviewed'     : ['checked', 'assessed', 'evaluated', 'examined'],
    'evaluated'    : ['assessed', 'reviewed', 'examined', 'analysed'],
    'assessed'     : ['evaluated', 'reviewed', 'examined', 'measured'],
    'obtained'     : ['acquired', 'retrieved', 'collected', 'gathered'],
    'collected'    : ['gathered', 'obtained', 'acquired', 'retrieved'],
    'prepared'     : ['organised', 'arranged', 'compiled', 'produced'],
    'interpreted'  : ['understood', 'analysed', 'examined', 'reviewed'],
    'implemented'  : ['applied', 'executed', 'carried out', 'followed'],
    'maintained'   : ['kept', 'preserved', 'sustained', 'upheld'],
    'managed'      : ['handled', 'controlled', 'administered', 'supervised'],
    'monitored'    : ['observed', 'tracked', 'checked', 'supervised'],
    'conducted'    : ['carried out', 'performed', 'executed', 'undertaken'],
    'performed'    : ['conducted', 'carried out', 'executed', 'undertaken'],
    'executed'     : ['performed', 'conducted', 'carried out', 'implemented'],
    'submitted'    : ['presented', 'provided', 'forwarded', 'sent'],
    'reported'     : ['documented', 'recorded', 'communicated', 'notified'],
    'documented'   : ['recorded', 'reported', 'noted', 'registered'],
    'recorded'     : ['documented', 'registered', 'noted', 'logged'],
    'updated'      : ['revised', 'modified', 'refreshed', 'amended'],
    'notified'     : ['informed', 'advised', 'alerted', 'communicated'],

    # Descriptive adjectives (non-keyword)
    'appropriate'  : ['suitable', 'correct', 'proper', 'relevant'],
    'relevant'     : ['applicable', 'appropriate', 'related', 'pertinent'],
    'applicable'   : ['relevant', 'appropriate', 'suitable', 'valid'],
    'valid'        : ['applicable', 'legitimate', 'appropriate', 'current'],
    'accurate'     : ['correct', 'precise', 'exact', 'proper'],
    'correct'      : ['accurate', 'proper', 'appropriate', 'exact'],
    'effective'    : ['efficient', 'successful', 'productive', 'adequate'],
    'proper'       : ['correct', 'appropriate', 'suitable', 'adequate'],
    'adequate'     : ['sufficient', 'appropriate', 'suitable', 'proper'],
    'sufficient'   : ['adequate', 'enough', 'appropriate', 'satisfactory'],
    'complete'     : ['full', 'thorough', 'comprehensive', 'finished'],
    'thorough'     : ['complete', 'comprehensive', 'detailed', 'rigorous'],

    # Nouns (non-keyword)
    'information'  : ['data', 'details', 'content', 'particulars'],
    'data'         : ['information', 'details', 'records', 'figures'],
    'details'      : ['information', 'particulars', 'specifics', 'data'],
    'conditions'   : ['requirements', 'criteria', 'circumstances', 'terms'],
    'criteria'     : ['conditions', 'requirements', 'standards', 'measures'],
    'measures'     : ['actions', 'steps', 'criteria', 'methods'],
    'activities'   : ['tasks', 'operations', 'functions', 'actions'],
    'tasks'        : ['activities', 'duties', 'functions', 'operations'],
    'duties'       : ['responsibilities', 'tasks', 'functions', 'obligations'],
    'responsibilities' : ['duties', 'obligations', 'functions', 'tasks'],
    'area'         : ['zone', 'region', 'section', 'location'],
    'areas'        : ['zones', 'regions', 'sections', 'locations'],
    'location'     : ['area', 'site', 'position', 'place'],
    'site'         : ['location', 'area', 'facility', 'premises'],
    'facility'     : ['site', 'premises', 'installation', 'location'],
    'personnel'    : ['staff', 'workers', 'employees', 'team'],
    'staff'        : ['personnel', 'workers', 'employees', 'team'],
    'workers'      : ['personnel', 'staff', 'employees', 'operators'],
    'operator'     : ['worker', 'technician', 'personnel', 'staff'],
    'operators'    : ['workers', 'technicians', 'personnel', 'staff'],
    'material'     : ['substance', 'content', 'component', 'item'],
    'materials'    : ['substances', 'components', 'items', 'supplies'],
    'equipment'    : ['apparatus', 'tools', 'machinery', 'instruments'],
    'tools'        : ['equipment', 'instruments', 'apparatus', 'devices'],
    'instrument'   : ['tool', 'device', 'equipment', 'apparatus'],
    'instruments'  : ['tools', 'devices', 'equipment', 'apparatus'],
    'method'       : ['approach', 'technique', 'process', 'procedure'],
    'methods'      : ['approaches', 'techniques', 'processes', 'procedures'],
    'process'      : ['procedure', 'method', 'approach', 'operation'],
    'processes'    : ['procedures', 'methods', 'approaches', 'operations'],
    'system'       : ['framework', 'structure', 'mechanism', 'approach'],
    'systems'      : ['frameworks', 'structures', 'mechanisms', 'approaches'],
    'plan'         : ['schedule', 'programme', 'outline', 'arrangement'],
    'programme'    : ['plan', 'schedule', 'project', 'initiative'],
    'schedule'     : ['plan', 'programme', 'timetable', 'timeline'],
    'standard'     : ['specification', 'criterion', 'benchmark', 'norm'],
    'standards'    : ['specifications', 'criteria', 'benchmarks', 'norms'],
    'specification': ['standard', 'requirement', 'criterion', 'detail'],
    'issue'        : ['problem', 'matter', 'concern', 'case'],
    'issues'       : ['problems', 'matters', 'concerns', 'cases'],
    'result'       : ['outcome', 'finding', 'output', 'conclusion'],
    'results'      : ['outcomes', 'findings', 'outputs', 'conclusions'],
    'outcome'      : ['result', 'finding', 'output', 'conclusion'],
}

# Built-in stopwords (no NLTK download needed as fallback)
STOPWORDS = {
    'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
    'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were', 'be', 'been',
    'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
    'could', 'should', 'may', 'might', 'shall', 'this', 'that', 'these',
    'those', 'it', 'its', 'all', 'each', 'such', 'not', 'no', 'nor',
    'which', 'who', 'whom', 'what', 'when', 'where', 'how', 'as', 'if',
    'so', 'than', 'into', 'onto', 'upon', 'within', 'without', 'during',
    'before', 'after', 'between', 'through', 'out', 'up', 'down', 'over',
    'under', 'again', 'further', 'then', 'both', 'either', 'neither',
    'any', 'some', 'other', 'same', 'own', 'while', 'although', 'because',
}

def _is_protected(word: str) -> bool:
    """Return True if the word (or a phrase it's part of) is a GOV keyword."""
    w = word.lower().strip()
    return w in GOV_PROTECTED_KEYWORDS or w in STOPWORDS

def _get_synonym(word: str) -> str:
    """
    Return a random synonym for word, or the original word if none found.
    Priority: 1) built-in SYNONYM_MAP, 2) WordNet (if installed).
    Never returns the original word as a synonym.
    """
    w = word.lower()
    # Built-in map first (domain-tuned, always available)
    if w in SYNONYM_MAP:
        candidates = [s for s in SYNONYM_MAP[w] if s.lower() != w]
        if candidates:
            return random.choice(candidates)

    # WordNet fallback (available after: nltk.download('wordnet'))
    try:
        from nltk.corpus import wordnet
        syns = wordnet.synsets(w)
        candidates = list({
            l.name().replace('_', ' ')
            for s in syns
            for l in s.lemmas()
            if l.name().lower() != w and '_' not in l.name()
        })
        if candidates:
            return random.choice(candidates)
    except Exception:
        pass   # WordNet not available — use built-in map only

    return word   # no synonym found, return original


# ── EDA Operations ─────────────────────────────────────────────────────────────

def eda_synonym_replace(sentence: str, alpha: float = ALPHA_SR) -> str:
    """
    SR — Replace a fraction (alpha) of eligible words with synonyms.
    Eligible = not a GOV keyword, not a stopword, has a known synonym.
    Preserves ALL GOV signal words.
    """
    words = sentence.split()
    n     = max(1, int(len(words) * alpha))

    eligible_idx = [
        i for i, w in enumerate(words)
        if not _is_protected(re.sub(r'[^a-z]', '', w.lower()))
        and re.sub(r'[^a-z]', '', w.lower()) in SYNONYM_MAP
    ]

    if not eligible_idx:
        return sentence

    chosen = random.sample(eligible_idx, min(n, len(eligible_idx)))
    for i in chosen:
        clean_word = re.sub(r'[^a-z]', '', words[i].lower())
        syn        = _get_synonym(clean_word)
        if syn != clean_word:
            # Preserve any trailing punctuation from the original word
            suffix     = re.sub(r'[a-z]', '', words[i].lower())
            words[i]   = syn + suffix

    return ' '.join(words)


def eda_random_swap(sentence: str, alpha: float = ALPHA_RS) -> str:
    """
    RS — Swap random pairs of adjacent words.
    Number of swaps = max(1, int(len(words) * alpha)).
    Never swaps a GOV keyword with a non-GOV word (would break meaning).
    """
    words = sentence.split()
    if len(words) < 4:
        return sentence

    n   = max(1, int(len(words) * alpha))
    new = words.copy()

    for _ in range(n):
        # Pick a random adjacent pair where neither word is a GOV keyword
        eligible_pairs = [
            i for i in range(len(new) - 1)
            if not _is_protected(re.sub(r'[^a-z]', '', new[i].lower()))
            and not _is_protected(re.sub(r'[^a-z]', '', new[i+1].lower()))
        ]
        if not eligible_pairs:
            break
        idx        = random.choice(eligible_pairs)
        new[idx], new[idx + 1] = new[idx + 1], new[idx]

    return ' '.join(new)


def eda_random_delete(sentence: str, p: float = P_RD) -> str:
    """
    RD — Randomly delete non-keyword words with probability p.
    Ensures at least 50% of words are retained and GOV keywords are never deleted.
    """
    words = sentence.split()
    if len(words) < 5:
        return sentence

    keep_min = max(4, int(len(words) * 0.5))
    new      = []
    deleted  = 0
    max_del  = len(words) - keep_min

    for w in words:
        clean = re.sub(r'[^a-z]', '', w.lower())
        if (not _is_protected(clean)
                and random.random() < p
                and deleted < max_del):
            deleted += 1
        else:
            new.append(w)

    return ' '.join(new) if new else sentence


def augment_sentence(sentence: str, n_aug: int = N_AUG) -> list:
    """
    Generate n_aug augmented variants of a single sentence.
    Each variant uses a different EDA operation or combination.
    Returns list of augmented strings (excluding the original).
    """
    ops = [
        lambda s: eda_synonym_replace(s, ALPHA_SR),
        lambda s: eda_random_swap(s, ALPHA_RS),
        lambda s: eda_random_delete(s, P_RD),
        # Combined: SR then RS (more diverse)
        lambda s: eda_random_swap(eda_synonym_replace(s, ALPHA_SR * 0.5), ALPHA_RS * 0.5),
    ]

    augmented = []
    seen      = {sentence}

    random.shuffle(ops)  # randomise operation order each call
    for op in ops * 2:   # cycle through ops until we have enough
        if len(augmented) >= n_aug:
            break
        result = op(sentence)
        if result not in seen and len(result.split()) >= 4:
            augmented.append(result)
            seen.add(result)

    return augmented[:n_aug]


# ── Main ───────────────────────────────────────────────────────────────────────

def run_augmentation():
    print("=" * 60)
    print("STEP 8 — GOV DATA AUGMENTATION (EDA)")
    print("=" * 60)
    print("\nTarget: boost GOV from ~132 → ~300+ training samples")
    print(f"Method: EDA (SR + RS + RD), {N_AUG} variants per GOV sentence")

    if not os.path.exists(INPUT_FILE):
        print(f"\n[ERROR] File not found: {INPUT_FILE}")
        print("Run 05_merge_labelled_new.py first to create v3.")
        return

    # Load dataset
    df = pd.read_csv(INPUT_FILE)
    print(f"\n  Original dataset     : {len(df)} sentences")
    print(f"  Label distribution:")
    for label, count in df['final_label'].value_counts().items():
        pct = count / len(df) * 100
        print(f"    {label:<6}: {count:>4} ({pct:.1f}%)")

    # Filter GOV sentences
    gov_df    = df[df['final_label'] == 'GOV'].copy()
    non_gov   = df[df['final_label'] != 'GOV'].copy()

    print(f"\n  GOV sentences to augment : {len(gov_df)}")
    print(f"  Expected new GOV samples : ~{len(gov_df) * N_AUG}")

    # Generate augmented GOV sentences
    aug_rows    = []
    aug_counter = 0

    for _, row in gov_df.iterrows():
        original_text = str(row['sentence_text']).lower().strip()
        variants      = augment_sentence(original_text, N_AUG)

        for i, aug_text in enumerate(variants):
            new_row                 = row.copy()
            new_row['sentence_id']  = f"AUG_{aug_counter:05d}"
            new_row['sentence_text']= aug_text
            new_row['word_count']   = len(aug_text.split())
            new_row['reviewed']     = True
            # Mark source for traceability
            if 'source' in new_row:
                new_row['source'] = 'augmented'
            aug_rows.append(new_row)
            aug_counter += 1

    aug_df = pd.DataFrame(aug_rows)

    print(f"\n  Augmented GOV generated  : {len(aug_df)}")
    print(f"  Sample augmented sentences (first 5):")
    for i, row in aug_df.head(5).iterrows():
        print(f"    [{i}] {row['sentence_text'][:100]}")

    # Merge: original + augmented GOV only
    df_augmented = pd.concat([df, aug_df], ignore_index=True)

    # Shuffle to avoid augmented sentences clustering at the end
    df_augmented = df_augmented.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    # Save
    df_augmented.to_csv(OUTPUT_FILE, index=False, encoding='utf-8')

    # Final stats
    print(f"\n" + "=" * 60)
    print("STEP 8 COMPLETE")
    print("=" * 60)
    print(f"\n  ── Dataset Size ────────────────────────────────────────")
    print(f"  Before augmentation : {len(df)} sentences")
    print(f"  After augmentation  : {len(df_augmented)} sentences")
    print(f"  New GOV added       : {len(aug_df)}")
    print(f"\n  ── New Label Distribution ──────────────────────────────")
    new_dist = df_augmented['final_label'].value_counts()
    for label in ['ENV', 'GOV', 'NONE']:
        count = new_dist.get(label, 0)
        pct   = count / len(df_augmented) * 100
        print(f"    {label:<6}: {count:>4} ({pct:.1f}%)")
    print(f"\n  ── Expected Training Set (~70%) ────────────────────────")
    for label in ['ENV', 'GOV', 'NONE']:
        count = new_dist.get(label, 0)
        print(f"    {label:<6}: ~{int(count * 0.70):>3} training samples")
    print(f"\n  Saved → {OUTPUT_FILE}")
    print(f"\n  ── NEXT STEPS ────────────────────────────────────────────")
    print(f"  1. Update INPUT_FILE in 05_tokenize_embed_v2.py:")
    print(f"       INPUT_FILE = '{OUTPUT_FILE}'")
    print(f"  2. Run the full training pipeline:")
    print(f"       python fyp_green_classifier\\scripts\\05_tokenize_embed_v2.py")
    print(f"       python fyp_green_classifier\\scripts\\06_train.py")
    print(f"       python fyp_green_classifier\\scripts\\07_evaluate.py")
    print(f"  3. Optional: install WordNet for richer SR synonyms:")
    print(f"       conda activate fyp_green")
    print(f"       python -c \"import nltk; nltk.download('wordnet')\"")


if __name__ == '__main__':
    run_augmentation()
