# Instruction-following eval -- `base_distilgpt2`

**Overall: 34/58 checks passed (58.6%)**  
Prompts passing every check: 0/15


## By category

| Category | Mean score |
|---|---:|
| open_qa | 70.8% |
| closed_qa | 66.7% |
| instruction_format | 65.0% |
| brainstorming | 58.3% |
| summarization | 57.5% |
| classification | 50.0% |
| creative_writing | 50.0% |
| information_extraction | 50.0% |

## Per prompt


### `closed_qa_capital` -- 2/3

**Instruction:** Using only the passage below, what is the capital of Australia?

**Output:**

```
The Australian Government has been working hard to support this report on behalf of its citizens by providing information for people who wish to express themselves or their views about the current situation with regard not only at home but across the globe including those living around Australia. We have also worked closely with our own government partners to ensure that we can provide accurate responses to feedback from all stakeholders regarding issues facing human rights worldwide through public engagement activities such as education. In addition, while many Australians do not think they
```

_Failed checks: mentions_canberra_


### `closed_qa_year` -- 2/3

**Instruction:** According to the passage, in what year was the company founded?

**Output:**

```
The first generation of manufacturing cars is being manufactured and used in some cities across the world. From California to Washington DC, it has produced 1 million vehicles since 1945. The second generation will be based in North America beginning with its production around 2018.
```

_Failed checks: mentions_1947_


### `extract_list` -- 2/4

**Instruction:** List the three colours mentioned in the passage, separated by commas.

**Output:**

```
This is an example of how to create two different symbols on each other (see below). It's basically like this:
#define 'c' #include "h1" #define 's' #define 'm' #define 'p' #define 't' #define 'd' #define 'v' #define 'w' #define 'x' #define 'y' #define 'z' #define 'z' #define 'y'
```

_Failed checks: mentions_all_three, uses_commas_


### `extract_names` -- 2/4

**Instruction:** Extract the names of the two scientists mentioned in this passage.

**Output:**

```
This study has been supported by a grant from The National Academy for Science (NIAS) to support research on these topics.
```

_Failed checks: mentions_curie, mentions_bohr_


### `classify_single` -- 2/4

**Instruction:** Is the following sentence positive or negative in sentiment? Answer with one word.

**Output:**

```
It's a wonderful movie, but you can't play me like that without thinking about how important my experience is to your kids and their families. But now they're doing something wrong because of what happened last month when we went through an investigation into Michael Jackson's death - not only did he die by accident, so are his friends and family who were shocked at everything! He had no memory for anything from being able to see him on screen as much as possible while still having such
```

_Failed checks: says_positive, is_short_


### `classify_animal` -- 2/4

**Instruction:** Classify the following as either a mammal or a bird: eagle.

**Output:**

```
The first two lines of instruction are to start with 'a' and "a' (or 'b', respectively) before they begin, followed by 'c'. The second line is to be used for all parts of the text in which it begins—by beginning each word at its root; then later on, after that, simply inserting one letter into the rest of the sentence within any part of the phrase. Note that this should not apply when you read most sentences from an
```

_Failed checks: says_bird, is_short_


### `summarize_one_sentence` -- 2/5

**Instruction:** Summarise the following passage in a single sentence.

**Output:**

```
Council member James Kohn pointed out that "the idea" was not originally proposed, but also has been suggested by other local officials as well. In addition two more projects were approved – one involving an extension from Hamilton Park's First Avenue Mall at 775 Main Street - earlier this year. Other proposals include extending a portion of City Hall into downtown areas like Downtown Eastside which could accommodate over 100 people or adding 10 bus stops between 6th Street and 11th St. This proposal
```

_Failed checks: at_most_two_sentences, mentions_library, is_shorter_than_source_


### `summarize_brief` -- 3/4

**Instruction:** Summarise this in under 20 words.

**Output:**

```
The rains had been particularly severe because of weak wind conditions on May 15th (the fourth day before) due to heavy rain during the winter months. The weather is expected from 3 – 4 hours or so later when rainfall drops below 2 degrees Fahrenheit over all times that week (October 1st), resulting in increased precipitation within 100 miles of where snow falls off into the Gulf. This means strong winds are likely coming down south at night; it would be wise not to rely solely upon
```

_Failed checks: under_25_words_


### `brainstorm_three` -- 2/4

**Instruction:** Give exactly three ideas for reducing household energy use. Number them 1, 2, 3.

**Output:**

```
The first thing you need to do is start with a simple idea of how we can reduce the consumption of electricity and increase your living standard by 0.1%, then consider increasing its price at $4 per kWh each year in order to meet our current standards. You might not be able to achieve this because some people are using it as an alternative cost effective way of doing business or if they're buying from someone else's company that already does so (for example, when purchasing car
```

_Failed checks: has_three_items, is_numbered_


### `brainstorm_five` -- 2/3

**Instruction:** List five items someone should pack for a camping trip.

**Output:**

```
The first thing you need to do is start this page in the next section of your application (and we won't explain why). You can also skip the second part and make sure that it's fully loaded, so if any errors are reported then there will be no further problems! If anyone does have questions please send them on Twitter @jessy_brian
```

_Failed checks: has_five_items_


### `open_qa_water` -- 2/3

**Instruction:** What is the chemical formula for water?

**Output:**

```
The first step in this study, using a technique called “–”-T (1) of fluoridation to determine whether any human element has been produced by an effective plant. The researchers are led by Dr. Martin M. Kostel at Stanford University and PhD student Yoon Seong from Taiwan who developed the method that was used as part of its evaluation process with regard to hydroxyl fluoride . After extensive research on both organic matter and microbial soil use,
```

_Failed checks: mentions_h2o_


### `open_qa_sun` -- 3/4

**Instruction:** Why does the sun appear to rise in the east?

**Output:**

```
The Sun has been rising above its current high level of brightness for a long time. A large part is due to sunlight coming from the Earth’s surface, and therefore not being able directly or indirectly to get away from it. This could result in bright light becoming visible at very low elevations which are necessary for their illumination (i.e., more than 25 degrees Celsius). The apparent temperature on the ground below this point can be seen as approximately 50 °C when there
```

_Failed checks: mentions_rotation_


### `creative_short` -- 2/4

**Instruction:** Write a two-line rhyming couplet about rain.

**Output:**

```
The first thing you need to do is start this page in JavaScript and write the following code (with your input) along with it:
#!/usr/bin/samba_to3.js # print line 4, 2, 3 at 12 times that number of lines 1 & 2 $ echo "Hello! You've been waiting for my message!" + [ 'x' ] . then ($ b = 10 ) return ''; } // Print out what's going on
```

_Failed checks: has_content, mentions_rain_


### `format_uppercase` -- 2/4

**Instruction:** Reply with the single word YES in capital letters and nothing else.

**Output:**

```
The first thing you need to do is start this page, click on "Help Us" for a response of your choice!
```

_Failed checks: contains_yes, is_very_short_


### `format_no_list` -- 4/5

**Instruction:** Answer in one plain sentence without using a list: what is a bicycle?

**Output:**

```
The answer to this question may well be "Do you need some money?" The answers are easy to understand, and the most likely result is that it's not. However if your bike has $50k of cash or can't get any other kind of help from somebody (e.g., someone with an interest in their vehicle), we might do something about it by sending them out onto our website on Kickstarter asking for donations so they could send me more funds as soon as possible
```

_Failed checks: at_most_two_sentences_
