import torch
import torch.nn as nn
import torch.optim as optim 
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

dataset = load_dataset("imdb")

reviews = dataset["train"]["text"][:5000] 
labels = dataset["train"]["label"][:5000]

# split dataset into train and test
X_train, X_test, y_train, y_test = train_test_split(
    reviews, labels, test_size=0.2, random_state=42
)

# convert text to numbers
vectorizer = TfidfVectorizer(max_features=5000)

X_train = vectorizer.fit_transform(X_train).toarray()
X_test = vectorizer.transform(X_test).toarray()

# convert data to tensor (multidimensional array)
X_train = torch.FloatTensor(X_train)
X_test = torch.FloatTensor(X_test)

# reshape y_train to have correct dimensions (-1 to 1)
y_train = torch.FloatTensor(y_train).reshape(-1, 1)
y_test = torch.FloatTensor(y_test).reshape(-1, 1)

# create the nn (the "brain")
class SimpleBrain(nn.Module):
    def __init__(self, input_size):  
        super().__init__()
        self.hidden_layer = nn.Linear(input_size, 128)
        self.relu = nn.ReLU()
        self.output_layer = nn.Linear(128, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.hidden_layer(x)
        x = self.relu(x)
        x = self.output_layer(x)
        self.sigmoid(x)
        return x

model = SimpleBrain(X_train.shape[1])

loss_fn = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr = 0.001)

epochs = 10 # keep lowish so model doesn't overfit

for epoch in range(epochs):
    predictions = model(X_train)
    loss = loss_fn(predictions, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.4f}")

print("Training complete!")

#no_grad() says not to update anything; JUST evaluating
with torch.no_grad():
    test_predictions = model(X_test)
    predicted_labels = (test_predictions >= 0.5).int()


y_pred = predicted_labels.numpy().flatten()
y_true = y_test.numpy().flatten()

print(f"Accuracy:  {accuracy_score(y_true, y_pred) * 100:.2f}%")
print(f"Precision: {precision_score(y_true, y_pred) * 100:.2f}%")
print(f"Recall:    {recall_score(y_true, y_pred) * 100:.2f}%")
print(f"F1-Score:  {f1_score(y_true, y_pred) * 100:.2f}%")

