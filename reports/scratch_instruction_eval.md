# Instruction-following eval -- `scratch`

**Overall: 38/58 checks passed (65.5%)**  
Prompts passing every check: 0/15


## By category

| Category | Mean score |
|---|---:|
| classification | 75.0% |
| brainstorming | 70.8% |
| closed_qa | 66.7% |
| instruction_format | 65.0% |
| summarization | 65.0% |
| information_extraction | 62.5% |
| open_qa | 54.2% |
| creative_writing | 50.0% |

## Per prompt


### `closed_qa_capital` -- 2/3

**Instruction:** Using only the passage below, what is the capital of Australia?

**Output:**

```
South Africa is the world.
```

_Failed checks: mentions_canberra_


### `closed_qa_year` -- 2/3

**Instruction:** According to the passage, in what year was the company founded?

**Output:**

```
The first known as a number of America
```

_Failed checks: mentions_1947_


### `extract_list` -- 3/4

**Instruction:** List the three colours mentioned in the passage, separated by commas.

**Output:**

```
South Africa
R&Mjali, and Washington, North America
```

_Failed checks: mentions_all_three_


### `extract_names` -- 2/4

**Instruction:** Extract the names of the two scientists mentioned in this passage.

**Output:**

```
Vosata
```

_Failed checks: mentions_curie, mentions_bohr_


### `classify_single` -- 3/4

**Instruction:** Is the following sentence positive or negative in sentiment? Answer with one word.

**Output:**

```
The book is a movie "Bary".  It is a dog that they are "or extinct.
```

_Failed checks: says_positive_


### `classify_animal` -- 3/4

**Instruction:** Classify the following as either a mammal or a bird: eagle.

**Output:**

```
Vangaroo include: wood, bass, and fruit.
```

_Failed checks: says_bird_


### `summarize_one_sentence` -- 4/5

**Instruction:** Summarise the following passage in a single sentence.

**Output:**

```
The United States is a number of people like this idea that are in South Africa.  It has been used to the world in the United States.
```

_Failed checks: mentions_library_


### `summarize_brief` -- 2/4

**Instruction:** Summarise this in under 20 words.

**Output:**

```
The most of the world's population are all countries to get some of the sun.  It has been the world in the United States.  The largest cities that have won not only be found in North America, including the United States, but there are two countries and Canada.  There are also known as a state-day and other countries with the United States.  This is also known as the United States, because they can be very good, and the US.
```

_Failed checks: under_25_words, mentions_topic_


### `brainstorm_three` -- 3/4

**Instruction:** Give exactly three ideas for reducing household energy use. Number them 1, 2, 3.

**Output:**

```
1.	You need a car, running and your ground
```

_Failed checks: has_three_items_


### `brainstorm_five` -- 2/3

**Instruction:** List five items someone should pack for a camping trip.

**Output:**

```
1.	You need a great place to make a lot of exercise, and your body. 
2. You can eat a variety of sleep, keep you have the body. Go to avoid a good time with your favorite. Once you could be too much day to learn a day of activities you are a walk on your heart or less comfortable and food that you will need to use to consider your favorite places to find a day.
3. Don't forget for you
```

_Failed checks: has_five_items_


### `open_qa_water` -- 1/3

**Instruction:** What is the chemical formula for water?

**Output:**

```
The sun has a water and the air
```

_Failed checks: mentions_h2o, does_not_echo_instruction_


### `open_qa_sun` -- 3/4

**Instruction:** Why does the sun appear to rise in the east?

**Output:**

```
The sun has the north of the air, and the world. A planet is a planet of California. It is the area in the end of the North America. The United States was the city.  You have been the United States, it is not a country.  This comes to be the United States.  During the state to the US state is that it will not known as well as the state.  After the United Kingdom.  This is the first for people
```

_Failed checks: mentions_rotation_


### `creative_short` -- 2/4

**Instruction:** Write a two-line rhyming couplet about rain.

**Output:**

```
The sky is the water and the air, this question in the water to the sun. It has been far to the water in the end of the hot. The earth is not take the water while it's right to the tree. I could need to fall and the water. The water does not the summer. 
The sun to the water is more water, the water is.  The surface of the water because it is a small and the water to turn. I
```

_Failed checks: has_content, mentions_rain_


### `format_uppercase` -- 2/4

**Instruction:** Reply with the single word YES in capital letters and nothing else.

**Output:**

```
The word of the primary object is a "B) in the world that they are not called a country, to the world in the end from the states were produced by the majority of the most popular language, so they are usually called "the country). The official instrument is the oldest "E"
```

_Failed checks: contains_yes, is_very_short_


### `format_no_list` -- 4/5

**Instruction:** Answer in one plain sentence without using a list: what is a bicycle?

**Output:**

```
The first place of the "The first "B)"
```

_Failed checks: mentions_bicycle_concept_
