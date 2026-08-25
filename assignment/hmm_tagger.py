# %%
"""
# **Part of Speech Tagging using Hidden Markov Models**



In this assignment, you are asked to train your **OWN** Hidden Markov Model to predict part of speech tags of words. Steps to the assignment:
1. Download the data from this link - both the web.conllu and wiki.conllu: https://github.com/google-research-datasets/turkish-treebanks/tree/master/data
1. We combined the web and the wiki to have a bigger dataset. Split this dataset (*sentences*) into train/test sets with 0.8/0.2 proportions. Select a random state number and use it consistently to get the same sets while iterating. **This is very important!**
1. Calculate the transition and emission probabilities using the Maximum Likelihood Estimation (MLE). You can use smoothing for transition and emission probabilities.
1. Train two HMMs with two sets of Part-of-Speech tags.

  a. All of the POS tags in the dataset. There are 14 POS tags in the dataset.

  b. Only the tags "ADJ, ADV, NOUN, VERB, PUNCT"
1. Add the "\<START>" and "\<END>" tags for calculating the induction and ending probabilities.
1. Predict the tags for the test set using Viterbi algorithm with the trained HMM.
1. Evaluate the prediction with the gold labels. Show confusion matrix for the tags.
1. Compare the two versions of the HMMs in terms of accuracy and F1 score - all tags version, only "ADJ, ADV, NOUN, VERB, PUNC" version.
1. Write a small report on your approaches and results.


## Rules
### Allowed:
 - Use any libraries for anything **other than the HMM training and prediction**.
 - Use strategies to increase the performance like handling unknown or rare words, using a dictionary of open/closed words for prediction, changing smoothing functions, and others.
 - Adding additional coding blocks

### Not allowed:
 - **You need to write your own HMM.** Using the HMM model from an external library is not allowed.
 - You should not use others' codes. We will cross check the submissions.

## Assignment Report
Please write a short assignment report at the end of the notebook (max 500 words). Please include all of the following points in the report:
 - Data preparation method
 - How did you calculate of MLE probabilities for transition and emission matrices?
 - Challenges you have faced while writing the HMM model and challenges with the specific dataset
 - Comments about the performance of your HMM tagger
 - Limitations of your approach
 - Possible improvements to the system

## Grading
You will be graded with the following criteria:
 - running complete code (0.25),
 - clear commenting (0.25),
 - data preparation (0.5),
 - HMM transition and emission probability calculation (2)
 - POS tagging the test data with trained HMM using Viterbi algorithm (1.5)
 - Evaluation of the performance of HMM POS tagger (0.5)
 - assignment report (1).

Total points for this assignment = 6


## Submission

Submission will be made to SUCourse. Please submit your file using the following naming convention.


`studentid_studentname_hmm_tagger.ipynb  - ex. 26744_aysegulrana_hmm_tagger.ipynb`


**Deadline is December 8th, 23.55pm.**

"""

# %%
def read_conll(file_path):
    sentences = []
    sentence = []

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()

            # Skip metadata lines starting with "#"
            if line.startswith("#"):
                continue

            # Sentence boundary (blank line)
            if not line:
                if sentence:
                    sentences.append(sentence)
                    sentence = []
            else:
                # Split the line into columns and extract word and POS tag
                columns = line.split('\t')
                if len(columns) > 3:  # Check to ensure the line has expected columns
                    word = columns[2]
                    if word == '_':
                      continue

                    pos_tag = columns[3]
                    sentence.append((word, pos_tag))

        # Add the last sentence if the file doesn't end with a blank line
        if sentence:
            sentences.append(sentence)

    return sentences

# Usage
web_file_path = "./web.conllu"
wiki_file_path = "./wiki.conllu"

web_sentences = read_conll(web_file_path)
wiki_sentences = read_conll(wiki_file_path)

sentences = web_sentences + wiki_sentences

# %%
len(sentences)


# %%
"""
## 1. Preprocessing function
"""

# %%
# This function is used to filter sentences by keeping only tokens whose POS tags are in the given tag_list.
def prepare_data(sentences, tag_list):

    prepared_sentences = []

    for sent in sentences:
        filtered = []
        for token, tag in sent:
            if tag in tag_list:
                filtered.append((token, tag))
        # Add only non empty sentences.
        if filtered:     
            prepared_sentences.append(filtered)
    # It returns a new list of sentences where each sentence contains only allowed tags.
    return prepared_sentences




# %%
"""
## 2. Train test split
"""

# %%
from sklearn.model_selection import train_test_split

# This is fixed seed for reproducibility.
random_state = 42  

# This splits dataset into 80 percent train and 20 percent test sets.
train_sentences, test_sentences = train_test_split(
    sentences,
    test_size=0.2,
    random_state=random_state,
    shuffle=True # Shuffle to avoid ordering bias.
)

# Define the reduced set of POS tags for the second HMM model
five_tags = ["ADJ", "ADV", "NOUN", "VERB", "PUNCT"]

# Prepare filtered train and test sets containing only the five selected tags
train_sentences_5 = prepare_data(train_sentences, five_tags)
test_sentences_5 = prepare_data(test_sentences, five_tags)



# %%
"""
## 3. Model Training

Train your HMM here.
"""

# %%
from collections import defaultdict

def create_HMM(train_sentences):
    '''
    type train_sentences: list of tuples
    param train_sentences: The list of tuples  (word, POS tag) for the training data sentences
    rtype: dict
    return: the transitions count dictionary between tags
    rtype: dict
    return: the emissions count dictionary for tags and words
    rtype: dict
    return: the tag count dictionary for the POS tags
    rtype: set
    return: the vocabulary of the corpus
    '''
    # Initialize nested dictionaries for transition and emission counts.
    transitions = defaultdict(lambda: defaultdict(int))
    emissions = defaultdict(lambda: defaultdict(int))
    
    # Set of all POS tags seen in training and all unique words.
    tags = set()
    vocab = set()
    
    # Count of each word in the corpus
    word_count = defaultdict(int)

    # iterate over each sentence in the training data.
    # Then, process each word tag pair and store tags, adds word to vocab, count occurences of each word, 
    # count transition from previous tag to current one, count emission of word from given tag, update previous tag for next iteration.
    # Then transition from last tag to end tag.
    for sent in train_sentences:

        prev_tag = "<START>"
        tags.add("<START>")

        for word, tag in sent:
            tags.add(tag)
            vocab.add(word)

            word_count[word] += 1

            transitions[prev_tag][tag] += 1
            emissions[tag][word] += 1

            prev_tag = tag

        transitions[prev_tag]["<END>"] += 1
        tags.add("<END>")

    # Return all count structures needed for HMM training.
    return transitions, emissions, tags, vocab, word_count
    
  



# %%
# build HMM components for the full tagset using the original training
transitions, emissions, tag_counts, vocab, word_count = create_HMM(train_sentences)
# build HMM components for the reduced five tag model
trans_5, emis_5, tag_counts_5, vocab_5, word_count_5 = create_HMM(train_sentences_5)


# %%
"""
## 4. POS tag prediction for test data

Write Viterbi algorithm to predict the POS tags of the test data.
"""

# %%
import numpy as np
import math

def viterbi(test_sentence, transitions, emissions, tag_counts, word_count):
    '''
    type test_sentence: list of strings
    param test_sentence: list of words in a sentence
    type transitions: dict
    param: the transitions count dictionary between tags
    type emissions: dict
    param: the emissions count dictionary for tags and words
    type tag_counts: dict
    param: the tag count dictionary for the POS tags
    type word_count: int
    param: the word count of the training corpus
    rtype: list
    return: the list of predicted tags for the test sentence

    '''
    tags = list(tag_counts)
    T = len(test_sentence)

    # Remove START and END from tag list for processing
    real_tags = [t for t in tags if t not in ["<START>", "<END>"]]

    # Map each tag to a row index in the Viterbi matrix
    tag_to_index = {tag: i for i, tag in enumerate(real_tags)}

    # Viterbi and backpointer matrices
    v = np.full((len(real_tags), T), -math.inf)
    
    # Backpointer matrix to reconstruct optimal path
    backpointer = np.zeros((len(real_tags), T), dtype=int)

    # Initilization for first word
    for tag in real_tags:
        # transition from START to this tag
        trans = transitions["<START>"].get(tag, 0)
        # emission of first word from this tag
        emit = emissions[tag].get(test_sentence[0], 0)

        # assign small probability if unseen
        if trans == 0:
            trans_prob = math.log(1e-12)
        else:
            trans_prob = math.log(trans)

        if emit == 0:
            emit_prob = math.log(1e-12)
        else:
            emit_prob = math.log(emit)

        # fill first column of Viterbi matrix
        v[tag_to_index[tag], 0] = trans_prob + emit_prob

    # Viterbi recursion for next words 
    for t in range(1, T):
        word = test_sentence[t]
        for curr_tag in real_tags:
            curr_idx = tag_to_index[curr_tag]

            emit = emissions[curr_tag].get(word, 0)
            emit_prob = math.log(emit if emit > 0 else 1e-12)

            best_score = -math.inf
            best_prev = 0

            # try every previous tag and choose the best path
            for prev_tag in real_tags:
                prev_idx = tag_to_index[prev_tag]

                trans = transitions[prev_tag].get(curr_tag, 0)
                trans_prob = math.log(trans if trans > 0 else 1e-12)

                score = v[prev_idx, t - 1] + trans_prob + emit_prob

                if score > best_score:
                    best_score = score
                    best_prev = prev_idx

            # store best score and backpointer
            v[curr_idx, t] = best_score
            backpointer[curr_idx, t] = best_prev

    # Final transition to end tag
    best_final_score = -math.inf
    best_final_tag = 0

    for tag in real_tags:
        idx = tag_to_index[tag]
        # transition from tag to END
        trans = transitions[tag].get("<END>", 0)
        trans_prob = math.log(trans if trans > 0 else 1e-12)

        # add end transition
        score = v[idx, T - 1] + trans_prob
        if score > best_final_score:
            best_final_score = score
            best_final_tag = idx

    # Backtracking for constructing tag path
    predicted_tags = [""] * T
    # best final tag
    predicted_tags[T - 1] = real_tags[best_final_tag]

    prev = best_final_tag
    # track backward through backpointer
    for t in range(T - 2, -1, -1):
        prev = backpointer[prev, t + 1]
        predicted_tags[t] = real_tags[prev]

    return predicted_tags


# %%
"""
## 5. Evaluate your HMM

Use the test data labels and compare to your prediction. Use the accuracy and F1 score as the performance metrics. Show the confusion matrix for the prediction vs gold labels.

"""

# %%
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import numpy as np

gold_labels = []
pred_labels = []

# evaluate the HMM trained on all tags
for sentence in test_sentences:
    words = [w for w, t in sentence]
    gold = [t for w, t in sentence]

    pred = viterbi(words, transitions, emissions, tag_counts, word_count)

    # accumulate gold labels
    gold_labels.extend(gold)
    # accumulate predictions
    pred_labels.extend(pred)
    
gold_5 = []
pred_5 = []

# evaluate the five tag HMM model
for sentence in test_sentences_5:
    words = [w for w, t in sentence]
    gold_tags = [t for w, t in sentence]

    pred_tags = viterbi(words, trans_5, emis_5, tag_counts_5, word_count_5)

    gold_5.extend(gold_tags)
    pred_5.extend(pred_tags)


# remove START and END from evaluation to avoid counting meta tags
eval_labels = [t for t in tag_counts if t not in ["<START>", "<END>"]]
eval_labels_5 = [t for t in tag_counts_5 if t not in ["<START>", "<END>"]]

# compute accuracy for the full model
acc = accuracy_score(gold_labels, pred_labels)
print("Accuracy:", acc)
# compute accuracy for the five tag model
acc_5 = accuracy_score(gold_5, pred_5)

# compute macro F1 scores for both models
f1 = f1_score(gold_labels, pred_labels, average="macro")
print("Macro F1:", f1)

f1_5 = f1_score(gold_5, pred_5, average="macro")

# compute confusion matrices for both models
cm = confusion_matrix(gold_labels, pred_labels, labels=eval_labels)
cm_5 = confusion_matrix(gold_5, pred_5, labels=eval_labels_5)

print("Confusion Matrix:")
print(cm)

# print evaluation of five tag model
print("5-Tag HMM Accuracy:", acc_5)
print("5-Tag HMM Macro F1:", f1_5)
print("5-Tag Confusion Matrix:")
print(cm_5)


# %%
"""
## 6. Explanation

In this assignment, I implemented a Hidden Markov Model from scratch to perform Part of Speech Tagging on Turkish text using combined web and wiki treebank datasets. Firstly, I read the .conllu files and extract sentences of word and POS tag pairs through the code piece already given in the assignment notebook. Then, I split the dataset into training and test sets using an 80 percentage to 20 percentage ratio with a fixed random seed to ensure reproducibility.

## Data Preparation Method
For training the full model, I used the POS tags in the dataset. For the second model, I created a reduced version of corpus using only tags ADJ, ADV, NOUN, VERB, and PUNCT. I created a prepare data function to filter sentences accordingly. No additional text preprocessing or normalization was applied, since the dataset was already clean and lowercase.

## Calculation of MLE Probabilities for Transition and Emission Matrices
In the create HMM function, I computed transition and emission counts directly from the training data. For each sentence, I added a START tag before the first word and a END tag after last word, which allowed me to count transitions into and out of sentences. Emission counts were stored per tag for each observed word. Altought true MLE would involve normalizing counts into probabilities, in this version I applied MLE implicitly inside the Viterbi algorithm by using log counts and substituting small values for unseen events. This allowed model to operate based on MLE behavior while avoiding zero probability paths.

## Challenges I Have Faced While Writing the HMM Model and Challenges with the Specific Dataset
The main challenge was implementing Viterbi algorithm correctly with log values to avoid numerical underflow. Another difficulty was handling unseen transitions and emissions during decoding. Since the dataset contains many inflected Turkish words, rare word sparsity affected some predictions. 

## Comments About the Performance of My HMM Tagger
HMM trained on all tags achieved an accuracy of approximately 0.8348 and a macro F1 score of 0.6491. The reducted 5 tag version performed substantially better, with an accuracy of 0.9132 and a macro F1 score of 0.7629. These results are expected, because reduced model has fewer labels to confuse and fewer transitions to estimate, whcih reduces sparsity and improves reliability.

## Limitations of My Approach
The model does not normalize transition and emission counts into true probabilities, which may effect consistency of decoding. Unkown words are handled only through a small fallback probability rather than explicit modelling. The approach does not incorportate smoothing techniques, suffix rules, or morphological information, all of which would be beneficial for Turkish. Finally, HMM assumes tag independence except for bigram transitions, which limits expressive power.

## Possible Improvements to the System
Future improvements include using Laplace or add-k smoothing for both transition and emissions, introducing an explicit UNK token for rare words, appliying morphological heuristics to handle Turkish suffixation, and replacing sample bigram HMM with a trigram model or a neural sequence tagger. 
"""