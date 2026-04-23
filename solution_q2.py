import csv

def load_data(filepath):
    rows = []
    with open(filepath, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                'x1' : int(row['glucose']),
                'x2' : int(row['bloodpressure']),
                'y' : int(row['diabetes'])
            })
    return rows

def stratified_split(data):
    class0 = [row for row in data if row['y'] == 0]
    class1 = [row for row in data if row['y'] == 1]
    split0 = int(len(class0) * 0.7)
    split1 = int(len(class1) * 0.7)
    train = class0[:split0] + class1[:split1]
    test = class0[split0:] + class1[split1:]
    return train, test

filepath = '/Users/atadural/Desktop/project 4 442/Naive-Bayes-Classification-Data.csv'
data = load_data(filepath)
train, test = stratified_split(data)

def compute_prior(train):
    total = len(train)
    county1 = sum(1 for row in train if row['y'] == 1)
    county0 = total - county1
    py = {0: county0 / total, 1: county1 / total}
    return py

py = compute_prior(train)

print("2.1.1 P(Y):")
print(f" P(Y=0) = {py[0]:.6f}")
print(f" P(Y=1) = {py[1]:.6f}")

def compute_p_x1_given_y(train):
    counts = {}
    y_totals = {0: 0, 1: 0}

    for row in train:
        y_totals[row['y']] += 1
        key = (row['x1'], row['y'])
        counts[key] = counts.get(key, 0) + 1
    
    p_x1_y = {}
    for (x1, y), cnt in counts.items():
        p_x1_y[(x1, y)] = cnt / y_totals[y]
    return p_x1_y

p_x1_y = compute_p_x1_given_y(train)

print("\n2.1.2 P(X1 | Y):")
for (x1, y), prob in sorted(p_x1_y.items()):
    print(f" P(X1={x1} | Y={y}) = {prob:.6f}")

def compute_p_x2_given_y(train):
    counts = {}
    y_totals = {0: 0, 1: 0}

    for row in train:
        y_totals[row['y']] += 1
        key = (row['x2'], row['y'])
        counts[key] = counts.get(key, 0) + 1
    
    p_x2_y = {}
    for (x2, y), cnt in counts.items():
        p_x2_y[(x2, y)] = cnt / y_totals[y]
    return p_x2_y

p_x2_y = compute_p_x2_given_y(train)

print("\n2.1.3 P(X2 | Y):")
for (x2, y), prob in sorted(p_x2_y.items()):
    print(f" P(X2={x2} | Y={y}) = {prob:.6f}")

def infer(x1, x2, p_y, p_x1_y, p_x2_y):
    scores = {}
    for y in [0, 1]:
        prior = p_y[y]
        likelihood_x1 = p_x1_y.get((x1, y), 0)
        likelihood_x2 = p_x2_y.get((x2, y), 0)
        scores[y] = prior * likelihood_x1 * likelihood_x2
    total = sum(scores.values())

    if total == 0:
        return {0: 0.5, 1: 0.5}
    return {y: scores[y] / total for y in scores}


def build_lookup_table(test, p_y, p_x1_y, p_x2_y):
    lookup = {}
    for row in test:
        pair = (row['x1'], row['x2'])
        if pair not in lookup:
            lookup[pair] = infer(pair[0], pair[1], p_y, p_x1_y, p_x2_y)
    return lookup

lookup_table = build_lookup_table(test, py, p_x1_y, p_x2_y)

print("\n2.2.2 Lookup table P(Y | X1, X2):")
for (x1, x2), probs in sorted(lookup_table.items()):
    print(f" P(Y | X1={x1}, X2={x2}) -> P(Y=0) = {probs[0]:.6f}, P(Y=1) = {probs[1]:.6f}")


def predict(test, lookup_table):
    predictions = []
    for row in test:
        pair = (row['x1'], row['x2'])
        probs = lookup_table[pair]
        y_pred = 1 if probs[1] > probs[0] else 0
        predictions.append((y_pred, row['y']))
    return predictions

predictions = predict(test, lookup_table)

print("\n2.3.1 Predictions (predicted, actual):")
for y_pred, y_true in predictions:
    print(f" Predicted: {y_pred}, Actual: {y_true}")

correct = sum(1 for y_pred, y_actual in predictions if y_pred == y_actual)
accuracy = correct / len(predictions)

print("\n2.3.2 Accuracy:")
print(f" Accuracy = {correct} / {len(predictions)} = {accuracy:.6f}")
