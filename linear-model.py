import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import Ridge

# Best hyperparameters found by Ted Underwood with grid search
alpha = 100
numvar = 8000

def get_word_frequencies(texts, titles, num_words_to_keep, vocab=None):
    if vocab is None:
        vectorizer = CountVectorizer(max_features=num_words_to_keep)
        X = vectorizer.fit_transform(texts)
        features = vectorizer.get_feature_names_out()
        count_array = X.toarray()
        featurefreq = np.sum(count_array, axis = 0)
        featuretuples = list(zip(featurefreq, features))
        featuretuples.sort(reverse = True)
        top_features = [x[1] for x in featuretuples[0:num_words_to_keep]]
        vectorizer = CountVectorizer(vocabulary = top_features)
        X = vectorizer.fit_transform(texts)
        count_array = X.toarray()
        df = pd.DataFrame(count_array, columns=top_features, index=titles)
        return df.iloc[:, :num_words_to_keep], top_features
    # Vocabulary is already supplied
    vectorizer = CountVectorizer(vocabulary=vocab)
    X = vectorizer.fit_transform(texts)
    count_array = X.toarray()
    df = pd.DataFrame(count_array, columns=vocab, index=titles)
    return df.iloc[:, :num_words_to_keep]

# Prep the training data
data2model = pd.read_csv('training-data-underwood_data2model.csv')
train_X, vocab = get_word_frequencies(data2model.text, data2model.title, num_words_to_keep=numvar)
train_y = data2model.time

# Train the linear model
model = Ridge(alpha=alpha)
model.fit(train_X, train_y)

# Prep the test data
test_data_df = pd.read_csv('test-data-gyauney.csv')
test_X = get_word_frequencies(test_data_df.text, test_data_df.title, num_words_to_keep=numvar, vocab=vocab)
test_y = test_data_df.time

test_predictions = model.predict(test_X)

for y, y_hat in zip(test_y, test_predictions):
    print(y, y_hat)