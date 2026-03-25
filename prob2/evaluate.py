"""
evaluate.py - Quantitative & Qualitative evaluation of generated names


This script computes the metrics requested in the assignment:
1. NOVELTY RATE: % of generated names NOT in the training set
   - High novelty = model is creative, not just memorizing
   - Low novelty = model is basically a lookup table (bad)

2. DIVERSITY: unique names / total generated names  
   - High diversity = model generates varied names
   - Low diversity = model keeps generating the same stuff (boring)

Plus some extra analysis:
- Average name length distribution
- Character frequency analysis
- Common patterns/suffixes

REFERENCES:
  [1] Li et al. (2016). "A Diversity-Promoting Objective Function for Neural 
      Conversation Models." NAACL-HLT 2016.
      - Discusses diversity metrics for generative models.
      - https://arxiv.org/abs/1510.03055

  [2] Hashimoto et al. (2019). "Unifying Human and Statistical Evaluation of 
      Natural Language Generation." NAACL 2019.
      - Quality vs diversity tradeoff.
      - https://arxiv.org/abs/1904.02792

  [3] Caccia et al. (2020). "Language GANs Falling Short."
      - Discusses evaluation metrics for text generation.
      - https://arxiv.org/abs/1811.02549

ALTERNATIVE METRICS WE COULD COMPUTE:
  - Perplexity: how surprised the model is by its own output
  - BLEU score: doesn't really apply to name generation
  - Character-level entropy: measures randomness of output
  - Frechet Distance: compare generated vs real distributions (fancy)
"""

import json
import os
from collections import Counter


def compute_novelty(generated_names, training_names):
    """
    Novelty Rate = (names NOT in training set) / (total generated names) * 100
    
    This measures creativity. If all generated names are from the training set,
    the model is just memorizing (novelty = 0%). If none are from the training set,
    the model is being fully creative (novelty = 100%).
    
    Ideal: somewhere around 70-90%. Too high might mean gibberish.
    
    We compare lowercase to be fair (case shouldn't matter).
    """
    training_set = set(name.strip().lower() for name in training_names)
    
    novel_count = 0
    for name in generated_names:
        if name.strip().lower() not in training_set:
            novel_count += 1
    
    novelty_rate = (novel_count / len(generated_names)) * 100 if generated_names else 0
    
    return novelty_rate, novel_count


def compute_diversity(generated_names):
    """
    Diversity = unique names / total generated names
    
    Simple ratio. 1.0 = every name is unique (perfect diversity).
    0.5 = half the names are duplicates.
    
    For 200 generated names, we'd hope for at least 0.7+ diversity.
    
    ALTERNATIVE: could use n-gram diversity (distinct-1, distinct-2 from Li et al. 2016)
    which measures variety at the character level, not just exact matches.
    """
    unique_names = set(name.strip().lower() for name in generated_names)
    diversity = len(unique_names) / len(generated_names) if generated_names else 0
    
    return diversity, len(unique_names)


def length_statistics(names):
    """
    Compute length distribution stats.
    Average, min, max, median length of names.
    """
    lengths = [len(name.strip()) for name in names]
    if not lengths:
        return {'avg': 0, 'min': 0, 'max': 0, 'median': 0, 'distribution': {}}
    
    lengths.sort()
    avg_len = sum(lengths) / len(lengths)
    median_len = lengths[len(lengths) // 2]
    
    # length distribution for histogram
    length_counts = Counter(lengths)
    
    return {
        'avg': round(avg_len, 2),
        'min': min(lengths),
        'max': max(lengths),
        'median': median_len,
        'distribution': dict(sorted(length_counts.items()))
    }


def char_frequency_analysis(names):
    """
    Analyze character frequencies in generated names.
    Useful for checking if the model learned the right character distribution.
    
    e.g., in Indian names, 'a' should be very common, 'z' should be rare.
    """
    all_chars = Counter()
    for name in names:
        for ch in name.strip().lower():
            all_chars[ch] += 1
    
    total = sum(all_chars.values())
    char_freq = {ch: round(count / total * 100, 2) 
                 for ch, count in all_chars.most_common()}
    
    return char_freq


def suffix_analysis(names, suffix_len=3):
    """
    Find common name endings (suffixes).
    Indian names have very distinctive suffixes: -esh, -ant, -ika, -avi, etc.
    """
    suffixes = Counter()
    for name in names:
        name = name.strip().lower()
        if len(name) >= suffix_len:
            suffixes[name[-suffix_len:]] += 1
    
    return dict(suffixes.most_common(20))


def prefix_analysis(names, prefix_len=2):
    """
    Find common name beginnings (prefixes).
    Many Indian names start with: Ra-, Su-, Ma-, Pr-, etc.
    """
    prefixes = Counter()
    for name in names:
        name = name.strip().lower()
        if len(name) >= prefix_len:
            prefixes[name[:prefix_len]] += 1
    
    return dict(prefixes.most_common(20))


def qualitative_analysis(generated_names, training_names):
    """
    Perform qualitative analysis on generated names.
    
    Categories:
    - Realistic: names that look like real Indian names
    - Novel & Realistic: not in training data but look plausible
    - Failure modes: too short, too long, gibberish, repeated chars
    """
    training_set = set(name.strip().lower() for name in training_names)
    
    analysis = {
        'memorized': [],      # exact copies from training data
        'novel_realistic': [], # new names that look real
        'too_short': [],       # 2 chars or less
        'too_long': [],        # 15+ chars
        'repeated_chars': [],  # names with suspicious character repetition
        'gibberish': [],       # names that don't look like real names
    }
    
    for name in generated_names:
        clean = name.strip()
        lower = clean.lower()
        
        if lower in training_set:
            analysis['memorized'].append(clean)
        elif len(clean) <= 2:
            analysis['too_short'].append(clean)
        elif len(clean) >= 15:
            analysis['too_long'].append(clean)
        elif any(ch * 3 in lower for ch in set(lower)):  # 3+ repeated chars
            analysis['repeated_chars'].append(clean)
        else:
            # check if it has reasonable vowel/consonant ratio
            vowels = sum(1 for ch in lower if ch in 'aeiou')
            ratio = vowels / len(lower) if lower else 0
            if ratio < 0.1 or ratio > 0.8:  # extreme ratios = probably gibberish
                analysis['gibberish'].append(clean)
            else:
                analysis['novel_realistic'].append(clean)
    
    return analysis


def full_evaluation(training_names=None, generated_dict=None, 
                    training_path='TrainingNames.txt',
                    generated_dir='generated'):
    """
    Run the complete evaluation pipeline.
    
    Can either receive data directly or load from files.
    Returns a comprehensive results dict.
    """
    # Load training names if not provided
    if training_names is None:
        with open(training_path, 'r') as f:
            training_names = [line.strip() for line in f if line.strip()]
    
    # Load generated names if not provided
    if generated_dict is None:
        generated_dict = {}
        if os.path.exists(generated_dir):
            for fname in os.listdir(generated_dir):
                if fname.endswith('_names.txt'):
                    model_name = fname.replace('_names.txt', '')
                    with open(os.path.join(generated_dir, fname), 'r') as f:
                        generated_dict[model_name] = [l.strip() for l in f if l.strip()]
    
    # Training data analysis
    print("\n" + "="*60)
    print("  EVALUATION RESULTS")
    print("="*60)
    
    print(f"\n  Training Data:")
    print(f"    Total names: {len(training_names)}")
    train_stats = length_statistics(training_names)
    print(f"    Avg length: {train_stats['avg']}")
    print(f"    Length range: {train_stats['min']} - {train_stats['max']}")
    
    results = {
        'training_stats': train_stats,
        'training_char_freq': char_frequency_analysis(training_names),
        'training_suffixes': suffix_analysis(training_names),
        'training_prefixes': prefix_analysis(training_names),
        'models': {}
    }
    
    # Evaluate each model
    for model_name, generated_names in generated_dict.items():
        print(f"\n  {'-'*50}")
        print(f"  Model: {model_name}")
        print(f"  {'-'*50}")
        print(f"    Generated: {len(generated_names)} names")
        
        # Novelty
        novelty_rate, novel_count = compute_novelty(generated_names, training_names)
        print(f"    Novelty Rate: {novelty_rate:.1f}% ({novel_count}/{len(generated_names)} novel)")
        
        # Diversity
        diversity, unique_count = compute_diversity(generated_names)
        print(f"    Diversity: {diversity:.3f} ({unique_count}/{len(generated_names)} unique)")
        
        # Length stats
        gen_stats = length_statistics(generated_names)
        print(f"    Avg name length: {gen_stats['avg']}")
        
        # Qualitative
        qual = qualitative_analysis(generated_names, training_names)
        print(f"    Memorized names: {len(qual['memorized'])}")
        print(f"    Novel & realistic: {len(qual['novel_realistic'])}")
        print(f"    Failure modes:")
        print(f"      - Too short: {len(qual['too_short'])}")
        print(f"      - Too long: {len(qual['too_long'])}")
        print(f"      - Repeated chars: {len(qual['repeated_chars'])}")
        print(f"      - Gibberish: {len(qual['gibberish'])}")
        
        # Sample outputs
        print(f"    Top 10 generated names:")
        for name in generated_names[:10]:
            marker = " (memorized)" if name.strip().lower() in set(n.strip().lower() for n in training_names) else " (novel)"
            print(f"      {name}{marker}")
        
        results['models'][model_name] = {
            'num_generated': len(generated_names),
            'novelty_rate': round(novelty_rate, 2),
            'novel_count': novel_count,
            'diversity': round(diversity, 4),
            'unique_count': unique_count,
            'length_stats': gen_stats,
            'char_freq': char_frequency_analysis(generated_names),
            'suffixes': suffix_analysis(generated_names),
            'prefixes': prefix_analysis(generated_names),
            'qualitative': {
                'memorized': qual['memorized'][:20],
                'novel_realistic': qual['novel_realistic'][:20],
                'too_short': qual['too_short'],
                'too_long': qual['too_long'],
                'repeated_chars': qual['repeated_chars'],
                'gibberish': qual['gibberish'][:20],
            },
            'all_names': generated_names,
        }
    
    # Save evaluation results
    # convert for JSON serialization
    save_results = {k: v for k, v in results.items()}
    for model_name in save_results.get('models', {}):
        if 'all_names' in save_results['models'][model_name]:
            save_results['models'][model_name]['sample_names'] = save_results['models'][model_name]['all_names'][:50]
    
    with open('evaluation_results.json', 'w') as f:
        json.dump(save_results, f, indent=2, default=str)
    print(f"\n  Results saved to evaluation_results.json")
    
    return results


if __name__ == '__main__':
    results = full_evaluation()
