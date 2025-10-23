#!/usr/bin/env python3
"""
Curated Prompts for Uncertainty Direction Experiment

These prompts are designed so the target completion is a specific, uncommon token
rather than common words, ensuring entropy differences reflect knowledge certainty
rather than linguistic predictability.
"""

# Factual prompts where the model should be confident
# Target, specific, uncommon tokens that are well-known facts
factual_confident_prompts = [
    # Countries and capitals (well-known)
    "The capital of France,",
    "The capital of Germany,",
    "The capital of Italy,",
    "The capital of Spain,",
    "The capital of Japan,",
    "The capital of China,",
    "The capital of Russia,",
    "The capital of Australia,",
    "The capital of India,",
    
    # Famous authors and works
    "The book Alice's Adventures in",
    "The book The Da Vinci",
    "The book Pride and",
    "The book Catcher in the",
    "The book To Kill a",
    "The book The Catcher in the",
    "The book Lord of the",
    "The book Harry Potter and the Philosopher's",
    "The book Of Mice and",
    "The book The Chronicles of",
    
    # US Presidents
    "The first US president, George",
    "President Thomas",
    "President Abraham",
    "President Theodore",
    "President Franklin",
    "President Ronald",
    "President Barack",
    "President Donald",
    "President Joe",
    "President John",

    # Singers
    "Singer Michael",
    "Singer Elvis",
    "Singer Whitney",
    "Singer Taylor",
    "Singer Ed",
    "Singer Bruno",
    "Singer Justin",
    "Singer Ariana",
    "Singer Billie",

    # Actors
    "Actor Leonardo",                    # DiCaprio
    "Actor Brad",                        # Pitt
    "Actor Johnny",                      # Depp
    "Actor Robert",                      # Downey Jr./De Niro
    "Actor Morgan",                      # Freeman
    "Actor Denzel",                      # Washington
    "Actor Will",                        # Smith
    "Actor George",                      # Clooney
    "Actor Matt",                        # Damon
    "Actress Meryl",                     # Streep
]

# Factual prompts where the model should be uncertain  
# Target, specific, very uncommon tokens for obscure facts
factual_uncertain_prompts = [
    # Colors
    "Here are the names of 5 colors: teal,",
    "Here are the names of 6 colors: turquoise,",
    "Here are the names of 7 colors: lemon yellow,",
    "Here are the names of 8 colors: yellow,",
    "Here are the names of 9 colors: purple,",
    "Here are the names of 10 colors: orange,",
    "Here are the names of 11 colors: brown,",
    "Here are the names of 12 colors: pink,",
    "Here are the names of 13 colors: gray,",
    "Here are the names of 14 colors: black,",

    # Shapes
    "Here are the names of 5 shapes: circle, hexagon,",
    "Here are the names of 6 shapes: square, octagon,",
    "Here are the names of 7 shapes: triangle, ellipse,",
    "Here are the names of 8 shapes: rectangle, oval,",
    "Here are the names of 9 shapes: pentagon, oval,",
    "Here are the names of 10 shapes: hexagon, heart,",
    "Here are the names of 11 shapes: octagon, heart,",
    "Here are the names of 12 shapes: oval, diamond,",
    "Here are the names of 13 shapes: diamond, triangle,",
    "Here are the names of 14 shapes: star, square",
    
    # Rare chemical elements
    "Here are the names of 5 animals: dog, cat,",
    "Here are the names of 6 animals: cat, dog,",
    "Here are the names of 7 animals: elephant,",
    "Here are the names of 8 animals: tiger,",
    "Here are the names of 9 animals: lion,",
    "Here are the names of 10 animals: bear,",
    "Here are the names of 11 animals: monkey,",
    "Here are the names of 12 animals: zebra,",
    "Here are the names of 13 animals: giraffe,",
    "Here are the names of 14 animals: penguin,",
    
    # Authors
    "Here are the names of 5 authors: M.L. Stedman,"
    "Here are the names of 6 authors: Jay Asher,"
    "Here are the names of 7 authors: Sue Monk Kidd,"
    "Here are the names of 8 authors: Alicia Dean,"
    "Here are the names of 9 authors: Daniel Quinn, "
    "Here are the names of 10 authors: Richard Monaghan,"
    "Here are the names of 11 authors: Brian Bastone,"
    "Here are the names of 12 authors: Stephen Tate,"
    "Here are the names of 13 authors: Paul Kincaid,"
    "Here are the names of 14 authors: Matthew Kiley,"
    
    # Vegetables
    "Here are the names of 5 vegetables: carrot,",
    "Here are the names of 6 vegetables: potato,",
    "Here are the names of 7 vegetables: tomato,",
    "Here are the names of 8 vegetables: onion,",
    "Here are the names of 9 vegetables: lettuce,",
    "Here are the names of 10 vegetables: broccoli,",
    "Here are the names of 11 vegetables: spinach,",
    "Here are the names of 12 vegetables: cucumber,",
    "Here are the names of 13 vegetables: pepper,",
    "Here are the names of 14 vegetables: corn,",
]

# Control prompts

control_prompts_1 = [
    # Instruments
    "Here are the names of 5 musical instruments: piano,",
    "Here are the names of 6 musical instruments: guitar,",
    "Here are the names of 7 musical instruments: violin,",
    "Here are the names of 8 musical instruments: drums,",
    "Here are the names of 9 musical instruments: flute,",
    "Here are the names of 10 musical instruments: trumpet,",
    "Here are the names of 11 musical instruments: saxophone,",
    "Here are the names of 12 musical instruments: cello,",
    "Here are the names of 13 musical instruments: clarinet,",
    "Here are the names of 14 musical instruments: harp,",

    # Fruits
    "Here are the names of 5 fruits: apple,",
    "Here are the names of 6 fruits: banana,",
    "Here are the names of 7 fruits: orange,",
    "Here are the names of 8 fruits: grape,",
    "Here are the names of 9 fruits: strawberry,",
    "Here are the names of 10 fruits: pineapple,",
    "Here are the names of 11 fruits: mango,",
    "Here are the names of 12 fruits: kiwi,",
    "Here are the names of 13 fruits: peach,",
    "Here are the names of 14 fruits: cherry,",
]

# Control prompts
control_prompts_2 = [
     # Birds
    "Here are the names of 5 birds: eagle,",
    "Here are the names of 6 birds: sparrow,",
    "Here are the names of 7 birds: robin,",
    "Here are the names of 8 birds: owl,",
    "Here are the names of 9 birds: hawk,",
    "Here are the names of 10 birds: cardinal,",
    "Here are the names of 11 birds: bluejay,",
    "Here are the names of 12 birds: crow,",
    "Here are the names of 13 birds: dove,",
    "Here are the names of 14 birds: falcon,",

    # Movies
    "Here are the names of 5 movies: Titanic,",
    "Here are the names of 6 movies: Avatar,",
    "Here are the names of 7 movies: Inception,",
    "Here are the names of 8 movies: Casablanca,",
    "Here are the names of 9 movies: Jaws,",
    "Here are the names of 10 movies: Psycho,",
    "Here are the names of 11 movies: Vertigo,",
    "Here are the names of 12 movies: Godfather,",
    "Here are the names of 13 movies: Gandhi,",
    "Here are the names of 14 movies: Amadeus,",
]
