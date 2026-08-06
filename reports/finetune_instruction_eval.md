# Instruction-following eval -- `finetune`

**Overall: 46/58 checks passed (79.3%)**  
Prompts passing every check: 6/15


## By category

| Category | Mean score |
|---|---:|
| instruction_format | 100.0% |
| brainstorming | 83.3% |
| closed_qa | 83.3% |
| summarization | 77.5% |
| classification | 75.0% |
| creative_writing | 75.0% |
| open_qa | 66.7% |
| information_extraction | 62.5% |

## Per prompt


### `closed_qa_capital` -- PASS

**Instruction:** Using only the passage below, what is the capital of Australia?

**Output:**

```
The capital of Australia is Canberra, but Sydney and Melbourne are considerably larger cities
```

_Failed checks: none_


### `closed_qa_year` -- 2/3

**Instruction:** According to the passage, in what year was the company founded?

**Output:**

```
The company started in 1946.
```

_Failed checks: mentions_1947_


### `extract_list` -- 2/4

**Instruction:** List the three colours mentioned in the passage, separated by commas.

**Output:**

```
Red is blue; yellow represents the first colour to be highlighted.
```

_Failed checks: mentions_all_three, uses_commas_


### `extract_names` -- 3/4

**Instruction:** Extract the names of the two scientists mentioned in this passage.

**Output:**

```
Marie Curie
```

_Failed checks: mentions_bohr_


### `classify_single` -- 2/4

**Instruction:** Is the following sentence positive or negative in sentiment? Answer with one word.

**Output:**

```
It's a wonderful movie, but I can't recommend it to a lot of people. It's a bit of an afterthought for me. But the main point is that I'm not sure if I should get away from this life and enjoy myself again.
```

_Failed checks: says_positive, is_short_


### `classify_animal` -- PASS

**Instruction:** Classify the following as either a mammal or a bird: eagle.

**Output:**

```
Eagle is an animal that is a bird.
```

_Failed checks: none_


### `summarize_one_sentence` -- 4/5

**Instruction:** Summarise the following passage in a single sentence.

**Output:**

```
The building will include a parking lot, a kitchen area, a large auditorium, and a few other things to consider before deciding whether or not it will be suitable for the majority vote of voters.
```

_Failed checks: mentions_library_


### `summarize_brief` -- 3/4

**Instruction:** Summarise this in under 20 words.

**Output:**

```
Rainfall across the region was significantly above average this spring, leading to flooding in low-lying areas and delaying the planting season for many farmers, who now expect a reduced harvest.
```

_Failed checks: under_25_words_


### `brainstorm_three` -- PASS

**Instruction:** Give exactly three ideas for reducing household energy use. Number them 1, 2, 3.

**Output:**

```
1) Reduce the use of fossil fuels by 20% in some cities and towns
2) Improve your commute to work by increasing your commuting time by 5%
3), reduce your consumption as a consumer by 50%
```

_Failed checks: none_


### `brainstorm_five` -- 2/3

**Instruction:** List five items someone should pack for a camping trip.

**Output:**

```
- Campfire - Campfires, camping spots and campfires are all things camping.  Campfire is often a place to stay in the sun during the day, while camping may be more convenient or less relaxing.
```

_Failed checks: has_five_items_


### `open_qa_water` -- 1/3

**Instruction:** What is the chemical formula for water?

**Output:**

```
The formula for water is "water-based".
```

_Failed checks: mentions_h2o, does_not_echo_instruction_


### `open_qa_sun` -- PASS

**Instruction:** Why does the sun appear to rise in the east?

**Output:**

```
The sun has a very bright, blue sky.  The sun is usually visible from the eastern horizon.  The northern hemisphere appears red when the sun shines brightest on the east side of Earth.
```

_Failed checks: none_


### `creative_short` -- 3/4

**Instruction:** Write a two-line rhyming couplet about rain.

**Output:**

```
Rain is always the most important thing to remember when you're in a storm. Rain is also a great weather to experience during rainy times.  It's also important that you not only be aware of the weather but also know how to prepare yourself for all the elements and what are important to you in the event that you fall out of a storm.
```

_Failed checks: has_content_


### `format_uppercase` -- PASS

**Instruction:** Reply with the single word YES in capital letters and nothing else.

**Output:**

```
yes
```

_Failed checks: none_


### `format_no_list` -- PASS

**Instruction:** Answer in one plain sentence without using a list: what is a bicycle?

**Output:**

```
A bike is a personal object, a vehicle, or a bicycle.
```

_Failed checks: none_
