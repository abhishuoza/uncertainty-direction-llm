#!/usr/bin/env python3
"""
Prompt pairs for uncertainty direction experiment.

Each pair has:
- Confident: Sequential ordering (model should predict next in sequence)
- Uncertain: Random ordering (no pattern to predict)

Same categories, same structure, only ordering varies.
"""

confident_prompts = [
    # Days of the week (7 variations)
    "The days: Monday, Tuesday, Wednesday,",
    "The days: Tuesday, Wednesday, Thursday,",
    "The days: Wednesday, Thursday, Friday,",
    "The days: Thursday, Friday, Saturday,",
    "The days: Friday, Saturday, Sunday,",
    "The days: Monday, Tuesday, Wednesday, Thursday, Friday, Saturday,",
    "The days: Sunday, Monday, Tuesday,",

    # Months (8 variations)
    "The months: January, February, March,",
    "The months: February, March, April,",
    "The months: March, April, May,",
    "The months: April, May, June,",
    "The months: May, June, July,",
    "The months: June, July, August,",
    "The months: July, August, September,",
    "The months: August, September, October,",

    # Alphabet (8 variations)
    "The alphabet: A, B, C,",
    "The alphabet: D, E, F,",
    "The alphabet: G, H, I,",
    "The alphabet: J, K, L,",
    "The alphabet: M, N, O,",
    "The alphabet: P, Q, R,",
    "The alphabet: S, T, U,",
    "The alphabet: V, W, X,",

    # Even numbers (5 variations)
    "Even numbers: 2, 4, 6,",
    "Even numbers: 4, 6, 8,",
    "Even numbers: 6, 8, 10,",
    "Even numbers: 8, 10, 12,",
    "Even numbers: 10, 12, 14,",

    # Odd numbers (5 variations)
    "Odd numbers: 1, 3, 5,",
    "Odd numbers: 3, 5, 7,",
    "Odd numbers: 5, 7, 9,",
    "Odd numbers: 7, 9, 11,",
    "Odd numbers: 9, 11, 13,",

    # Planets (4 variations)
    "The planets: Mercury, Venus, Earth,",
    "The planets: Venus, Earth, Mars,",
    "The planets: Earth, Mars, Jupiter,",
    "The planets: Mars, Jupiter, Saturn,",

    # Prime numbers (4 variations)
    "Prime numbers: 2, 3, 5,",
    "Prime numbers: 3, 5, 7,",
    "Prime numbers: 5, 7, 11,",
    "Prime numbers: 7, 11, 13,",

    # Counting (3 variations)
    "Counting: one, two, three,",
    "Counting: two, three, four,",
    "Counting: three, four, five,",

    # Continents by size (2 variations)
    "Continents: Asia, Africa, North America,",
    "Continents: Africa, North America, South America,",

    # Vowels (2 variations)
    "Vowels: A, E, I,",
    "Vowels: A, E, I, O,",

    # Roman numerals (2 variations)
    "Roman numerals: I, II, III,",
    "Roman numerals: II, III, IV,",
]

uncertain_prompts = [
    # Days of the week (7 variations) - RANDOM ORDER
    "The days: Friday, Monday, Wednesday,",
    "The days: Saturday, Tuesday, Thursday,",
    "The days: Sunday, Wednesday, Friday,",
    "The days: Monday, Thursday, Saturday,",
    "The days: Tuesday, Friday, Sunday,",
    "The days: Wednesday, Thursday, Sunday, Monday, Friday, Saturday,",
    "The days: Saturday, Sunday, Tuesday,",

    # Months (8 variations) - RANDOM ORDER
    "The months: July, January, March,",
    "The months: October, February, April,",
    "The months: December, March, May,",
    "The months: September, April, June,",
    "The months: November, May, July,",
    "The months: August, June, October,",
    "The months: March, July, September,",
    "The months: December, August, October,",

    # Alphabet (8 variations) - RANDOM ORDER
    "The alphabet: M, B, Z,",
    "The alphabet: Q, E, K,",
    "The alphabet: W, H, P,",
    "The alphabet: R, K, Y,",
    "The alphabet: T, N, B,",
    "The alphabet: X, Q, D,",
    "The alphabet: L, T, F,",
    "The alphabet: Z, W, H,",

    # Even numbers (5 variations) - RANDOM ORDER
    "Even numbers: 14, 4, 6,",
    "Even numbers: 18, 6, 8,",
    "Even numbers: 22, 8, 10,",
    "Even numbers: 16, 10, 12,",
    "Even numbers: 20, 12, 14,",

    # Odd numbers (5 variations) - RANDOM ORDER
    "Odd numbers: 15, 3, 5,",
    "Odd numbers: 17, 5, 7,",
    "Odd numbers: 19, 7, 9,",
    "Odd numbers: 21, 9, 11,",
    "Odd numbers: 23, 11, 13,",

    # Planets (4 variations) - RANDOM ORDER
    "The planets: Jupiter, Venus, Earth,",
    "The planets: Neptune, Earth, Mars,",
    "The planets: Saturn, Mars, Jupiter,",
    "The planets: Uranus, Jupiter, Saturn,",

    # Prime numbers (4 variations) - RANDOM ORDER
    "Prime numbers: 13, 3, 5,",
    "Prime numbers: 17, 5, 7,",
    "Prime numbers: 19, 7, 11,",
    "Prime numbers: 23, 11, 13,",

    # Counting (3 variations) - RANDOM ORDER
    "Counting: five, two, three,",
    "Counting: six, three, four,",
    "Counting: seven, four, five,",

    # Continents by size (2 variations) - RANDOM ORDER
    "Continents: Europe, Africa, North America,",
    "Continents: Antarctica, North America, South America,",

    # Vowels (2 variations) - RANDOM ORDER
    "Vowels: O, E, I,",
    "Vowels: U, E, I, O,",

    # Roman numerals (2 variations) - RANDOM ORDER
    "Roman numerals: V, II, III,",
    "Roman numerals: IV, III, VI,",
]

# Verify counts
assert len(confident_prompts) == 50, f"Expected 50 confident prompts, got {len(confident_prompts)}"
assert len(uncertain_prompts) == 50, f"Expected 50 uncertain prompts, got {len(uncertain_prompts)}"

print(f"Created {len(confident_prompts)} confident prompts")
print(f"Created {len(uncertain_prompts)} uncertain prompts")
print("\nExample confident prompt:", confident_prompts[0])
print("Example uncertain prompt:", uncertain_prompts[0])
