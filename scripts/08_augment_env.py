"""
08_augment_env.py — EDA Augmentation for ENV Sentences

WHY THIS EXISTS:
  Even with v6 achieving 88.3% accuracy and all academic targets hit,
  ENV Recall is only 79.3% — meaning ~22% of genuine green sentences
  are missed. Since ENV recall directly drives the GREEN/NON-GREEN verdict,
  improving it strengthens the system's core function.

  Root cause: 272 ENV training samples is insufficient for the model to
  learn stable ENV patterns. ENV overlaps heavily with NONE (work activities
  that look similar to environmental work activities), making it harder to
  classify than GOV which has structurally distinct compliance language.

WHAT IT DOES:
  1. Loads sentences_labelled_v3_aug.csv (2060 sentences — already has GOV aug)
  2. Filters ORIGINAL ENV sentences only (not previously augmented ones)
  3. Generates N_AUG=1 augmented variant per ENV sentence using EDA:
       SR — Synonym Replacement (protects ENV keywords like solar, water, waste)
       RS — Random Swap (swaps adjacent non-keyword pairs)
       RD — Random Deletion (drops non-keyword words at 10% probability)
  4. Saves as sentences_labelled_v3_aug2.csv

EXPECTED OUTCOME:
  ENV training samples: 272 → ~544 (+100%)
  Dataset size: 2060 → ~2448 sentences
  Expected improvement: ENV Recall 79.3% → 83-88%

NEXT STEPS AFTER RUNNING:
  1. Update INPUT_FILE in 05_tokenize_embed_v2.py:
       INPUT_FILE = 'fyp_green_classifier/data/labelled/sentences_labelled_v3_aug2.csv'
  2. Run pipeline:
       python fyp_green_classifier\\scripts\\05_tokenize_embed_v2.py
       python fyp_green_classifier\\scripts\\06_train.py
       python fyp_green_classifier\\scripts\\07_evaluate.py

NOTE:
  We use N_AUG=1 (not 2) to avoid making ENV the dominant class.
  With N_AUG=1 the balance stays reasonable:
    ENV: ~31%  GOV: ~23%  NONE: ~45%
"""

import pandas as pd
import numpy as np
import random
import re
import os

# ── Paths ──────────────────────────────────────────────────────────────────────
INPUT_FILE  = 'fyp_green_classifier/data/labelled/sentences_labelled_v3_aug.csv'
OUTPUT_FILE = 'fyp_green_classifier/data/labelled/sentences_labelled_v3_aug2.csv'

# ── EDA Hyperparameters ────────────────────────────────────────────────────────
N_AUG       = 1        # 1 variant per ENV sentence (balanced, avoids ENV dominating)
ALPHA_SR    = 0.15     # fraction of words to synonym-replace
ALPHA_RS    = 0.15     # fraction of word pairs to swap
P_RD        = 0.10     # probability of deleting each word
RANDOM_SEED = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ══════════════════════════════════════════════════════════════════
# ENV KEYWORD PROTECTION LIST
# These words carry the ENV signal — NEVER replace or delete them.
# ENV sentences are about direct environmental work, so these core
# domain terms must be preserved to maintain the label's validity.
# ══════════════════════════════════════════════════════════════════
ENV_PROTECTED_KEYWORDS = {
    # Solar / energy
    'solar', 'photovoltaic', 'pv', 'renewable', 'energy', 'wind', 'turbine',
    'biomass', 'biogas', 'geothermal', 'hydroelectric', 'electricity',
    'ev', 'evc', 'electric', 'battery', 'inverter', 'panel', 'module',
    'grid', 'wiring', 'cable', 'mounting', 'racking', 'commissioning',

    # Water
    'water', 'wastewater', 'sewage', 'treatment', 'filtration', 'purification',
    'ndwqs', 'effluent', 'discharge', 'drinking', 'reservoir', 'catchment',
    'desalination', 'membrane', 'chlorination', 'coagulation', 'sedimentation',

    # Waste management
    'waste', 'recycling', 'recycle', 'composting', 'landfill', 'disposal',
    'hazardous', 'organic', 'segregation', 'collection', 'sorting',

    # Environmental
    'environmental', 'environment', 'emission', 'carbon', 'greenhouse',
    'pollution', 'contamination', 'biodiversity', 'ecosystem',
    'green', 'sustainable', 'sustainability', 'conservation',
    'ems', 'iso', 'ecological', 'habitat', 'species',

    # Green building / efficiency
    'efficiency', 'insulation', 'hvac', 'acmv', 'cooling', 'heating',
    'ventilation', 'lighting', 'retrofit', 'audit',

    # Key verbs specific to ENV
    'install', 'installing', 'installation',
    'commission', 'commissioning',
    'monitor', 'monitoring',
    'operate', 'operating', 'operation',
    'maintain', 'maintaining',
    'treat', 'treating',
    'reduce', 'reducing',
    'conserve', 'conserving',
}

# Stopwords (inline, no NLTK needed)
STOPWORDS = {
    'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
    'of', 'with', 'by', 'from', 'is', 'are', 'was', 'were', 'be', 'been',
    'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
    'could', 'should', 'may', 'might', 'shall', 'this', 'that', 'these',
    'those', 'it', 'its', 'all', 'each', 'such', 'not', 'no', 'nor',
    'which', 'who', 'what', 'when', 'where', 'how', 'as', 'if', 'so',
    'than', 'into', 'onto', 'upon', 'within', 'without', 'during',
    'before', 'after', 'between', 'through', 'out', 'up', 'down', 'over',
    'under', 'again', 'further', 'then', 'both', 'either', 'any', 'some',
    'other', 'same', 'own', 'while', 'although', 'because',
}

# Synonym map for common non-keyword words in ENV sentences
SYNONYM_MAP = {
    'identified'   : ['determined', 'established', 'recognised', 'confirmed'],
    'determined'   : ['identified', 'established', 'confirmed', 'ascertained'],
    'confirmed'    : ['verified', 'validated', 'established', 'identified'],
    'checked'      : ['verified', 'confirmed', 'reviewed', 'inspected'],
    'reviewed'     : ['checked', 'assessed', 'evaluated', 'examined'],
    'evaluated'    : ['assessed', 'reviewed', 'examined', 'analysed'],
    'assessed'     : ['evaluated', 'reviewed', 'examined', 'measured'],
    'obtained'     : ['acquired', 'retrieved', 'collected', 'gathered'],
    'collected'    : ['gathered', 'obtained', 'acquired', 'retrieved'],
    'prepared'     : ['organised', 'arranged', 'compiled', 'produced'],
    'implemented'  : ['applied', 'executed', 'carried out', 'followed'],
    'maintained'   : ['kept', 'preserved', 'sustained', 'upheld'],
    'managed'      : ['handled', 'controlled', 'administered', 'supervised'],
    'conducted'    : ['carried out', 'performed', 'executed', 'undertaken'],
    'performed'    : ['conducted', 'carried out', 'executed', 'undertaken'],
    'submitted'    : ['presented', 'provided', 'forwarded', 'sent'],
    'reported'     : ['documented', 'recorded', 'communicated', 'notified'],
    'documented'   : ['recorded', 'reported', 'noted', 'registered'],
    'recorded'     : ['documented', 'registered', 'noted', 'logged'],
    'updated'      : ['revised', 'modified', 'refreshed', 'amended'],
    'appropriate'  : ['suitable', 'correct', 'proper', 'relevant'],
    'relevant'     : ['applicable', 'appropriate', 'related', 'pertinent'],
    'applicable'   : ['relevant', 'appropriate', 'suitable', 'valid'],
    'accurate'     : ['correct', 'precise', 'exact', 'proper'],
    'effective'    : ['efficient', 'successful', 'productive', 'adequate'],
    'adequate'     : ['sufficient', 'appropriate', 'suitable', 'proper'],
    'complete'     : ['full', 'thorough', 'comprehensive', 'finished'],
    'information'  : ['data', 'details', 'content', 'particulars'],
    'data'         : ['information', 'details', 'records', 'figures'],
    'conditions'   : ['requirements', 'criteria', 'circumstances', 'terms'],
    'criteria'     : ['conditions', 'requirements', 'standards', 'measures'],
    'activities'   : ['tasks', 'operations', 'functions', 'actions'],
    'tasks'        : ['activities', 'duties', 'functions', 'operations'],
    'area'         : ['zone', 'region', 'section', 'location'],
    'areas'        : ['zones', 'regions', 'sections', 'locations'],
    'location'     : ['area', 'site', 'position', 'place'],
    'site'         : ['location', 'area', 'facility', 'premises'],
    'personnel'    : ['staff', 'workers', 'employees', 'team'],
    'equipment'    : ['apparatus', 'tools', 'machinery', 'instruments'],
    'material'     : ['substance', 'content', 'component', 'item'],
    'materials'    : ['substances', 'components', 'items', 'supplies'],
    'method'       : ['approach', 'technique', 'process', 'procedure'],
    'methods'      : ['approaches', 'techniques', 'processes', 'procedures'],
    'system'       : ['framework', 'structure', 'mechanism', 'approach'],
    'standard'     : ['specification', 'criterion', 'benchmark', 'norm'],
    'result'       : ['outcome', 'finding', 'output', 'conclusion'],
    'results'      : ['outcomes', 'findings', 'outputs', 'conclusions'],
}


def _is_protected(word: str) -> bool:
    w = word.lower().strip()
    return w in ENV_PROTECTED_KEYWORDS or w in STOPWORDS


def _get_synonym(word: str) -> str:
    w = word.lower()
    if w in SYNONYM_MAP:
        candidates = [s for s in SYNONYM_MAP[w] if s.lower() != w]
        if candidates:
            return random.choice(candidates)
    try:
        from nltk.corpus import wordnet
        syns = wordnet.synsets(w)
        candidates = list({
            l.name().replace('_', ' ')
            for s in syns for l in s.lemmas()
            if l.name().lower() != w and '_' not in l.name()
        })
        if candidates:
            return random.choice(candidates)
    except Exception:
        pass
    return word


def eda_synonym_replace(sentence: str, alpha: float = ALPHA_SR) -> str:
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
            suffix   = re.sub(r'[a-z]', '', words[i].lower())
            words[i] = syn + suffix
    return ' '.join(words)


def eda_random_swap(sentence: str, alpha: float = ALPHA_RS) -> str:
    words = sentence.split()
    if len(words) < 4:
        return sentence
    n   = max(1, int(len(words) * alpha))
    new = words.copy()
    for _ in range(n):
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
    ops = [
        lambda s: eda_synonym_replace(s, ALPHA_SR),
        lambda s: eda_random_swap(s, ALPHA_RS),
        lambda s: eda_random_delete(s, P_RD),
        lambda s: eda_random_swap(eda_synonym_replace(s, ALPHA_SR * 0.5), ALPHA_RS * 0.5),
    ]
    augmented = []
    seen      = {sentence}
    random.shuffle(ops)
    for op in ops * 2:
        if len(augmented) >= n_aug:
            break
        result = op(sentence)
        if result not in seen and len(result.split()) >= 4:
            augmented.append(result)
            seen.add(result)
    return augmented[:n_aug]


def run_augmentation():
    print("=" * 60)
    print("STEP 8b — ENV SENTENCE AUGMENTATION (EDA)")
    print("=" * 60)
    print(f"\nPurpose: Boost ENV Recall from 79.3% toward 85%+")
    print(f"Method : EDA (SR + RS + RD), {N_AUG} variant per original ENV sentence")
    print(f"Input  : {INPUT_FILE}  (already has GOV augmentation)")
    print(f"Output : {OUTPUT_FILE}")

    if not os.path.exists(INPUT_FILE):
        print(f"\n[ERROR] File not found: {INPUT_FILE}")
        print("Expected sentences_labelled_v3_aug.csv (with GOV augmentation).")
        return

    df = pd.read_csv(INPUT_FILE)
    print(f"\n  Input dataset size   : {len(df)} sentences")
    print(f"  Label distribution:")
    for label, count in df['final_label'].value_counts().items():
        pct = count / len(df) * 100
        print(f"    {label:<6}: {count:>4} ({pct:.1f}%)")

    # Only augment ORIGINAL ENV sentences, not previously augmented ones
    # Augmented sentences have sentence_id starting with 'AUG_'
    if 'sentence_id' in df.columns:
        original_env = df[
            (df['final_label'] == 'ENV') &
            (~df['sentence_id'].astype(str).str.startswith('AUG_'))
        ].copy()
    else:
        original_env = df[df['final_label'] == 'ENV'].copy()

    non_env = df[df['final_label'] != 'ENV'].copy()

    print(f"\n  Original ENV sentences to augment : {len(original_env)}")
    print(f"  Expected new ENV variants          : ~{len(original_env) * N_AUG}")
    print(f"  (Skipping any already-augmented ENV rows)")

    # Generate augmented ENV sentences
    aug_rows    = []
    aug_counter = 0

    for _, row in original_env.iterrows():
        original_text = str(row['sentence_text']).lower().strip()
        variants      = augment_sentence(original_text, N_AUG)

        for aug_text in variants:
            new_row                  = row.copy()
            new_row['sentence_id']   = f"ENV_AUG_{aug_counter:05d}"
            new_row['sentence_text'] = aug_text
            new_row['word_count']    = len(aug_text.split())
            new_row['reviewed']      = True
            if 'source' in new_row:
                new_row['source'] = 'augmented_env'
            aug_rows.append(new_row)
            aug_counter += 1

    aug_df = pd.DataFrame(aug_rows)

    print(f"\n  Augmented ENV sentences generated : {len(aug_df)}")
    print(f"\n  Sample augmented ENV sentences:")
    for i, row in aug_df.head(5).iterrows():
        print(f"    {row['sentence_text'][:100]}")

    # Merge: original dataset + new augmented ENV rows
    df_augmented = pd.concat([df, aug_df], ignore_index=True)
    df_augmented = df_augmented.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    df_augmented.to_csv(OUTPUT_FILE, index=False, encoding='utf-8')

    # Final stats
    new_dist = df_augmented['final_label'].value_counts()
    total    = len(df_augmented)

    print(f"\n" + "=" * 60)
    print("AUGMENTATION COMPLETE")
    print("=" * 60)
    print(f"\n  ── Dataset Size ────────────────────────────────────────")
    print(f"  Before augmentation : {len(df)} sentences")
    print(f"  After augmentation  : {total} sentences")
    print(f"  New ENV added       : {len(aug_df)}")
    print(f"\n  ── New Label Distribution ──────────────────────────────")
    for label in ['ENV', 'GOV', 'NONE']:
        count = new_dist.get(label, 0)
        pct   = count / total * 100
        print(f"    {label:<6}: {count:>4} ({pct:.1f}%)")
    print(f"\n  ── Expected Training Set (~70%) ────────────────────────")
    for label in ['ENV', 'GOV', 'NONE']:
        count = new_dist.get(label, 0)
        print(f"    {label:<6}: ~{int(count * 0.70):>3} training samples")
    print(f"\n  Saved → {OUTPUT_FILE}")
    print(f"\n  ── NEXT STEPS ──────────────────────────────────────────")
    print(f"  1. In 05_tokenize_embed_v2.py, change INPUT_FILE to:")
    print(f"     INPUT_FILE = '{OUTPUT_FILE}'")
    print(f"  2. Run tokenizer:")
    print(f"       python fyp_green_classifier\\scripts\\05_tokenize_embed_v2.py")
    print(f"  3. Train (use existing 06_train.py — v6 with GOV 10x):")
    print(f"       python fyp_green_classifier\\scripts\\06_train.py")
    print(f"  4. Evaluate:")
    print(f"       python fyp_green_classifier\\scripts\\07_evaluate.py")
    print(f"\n  Note: Keep GOV_WEIGHT = 10.0x in 06_train.py (unchanged from v6)")
    print(f"  The ENV augmentation alone should push ENV Recall without")
    print(f"  needing to change weights.")


if __name__ == '__main__':
    run_augmentation()
