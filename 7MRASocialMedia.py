import pandas as pd 
from textblob import TextBlob 
import matplotlib.pyplot as plt 
from wordcloud import WordCloud 
import seaborn as sns 
import re 

# Step 1: Create dummy dataset of medical reviews 
data = { 
    'Review': [ 
        "The doctor was very kind and explained everything clearly.",
        "I experienced severe side effects from the medicine.",
        "The hospital staff were rude and unhelpful.",
        "Excellent treatment, I feel much better now!",
        "The service is okay, but the waiting time is too long.",
        "I am satisfied with my consultation today.",
        "The medicine did not work at all.",
        "Great experience with the nurses and support staff.",
        "Terrible experience, would not recommend this hospital.",
        "Average service, nothing special."
    ] 
} 

df = pd.DataFrame(data) 

# Step 2: Preprocessing function 
def preprocess_text(text): 
    # Convert to lowercase 
    text = text.lower() 
    # Remove punctuation, numbers, special characters 
    text = re.sub(r'[^a-z\s]', '', text) 
    return text 

df['Cleaned_Review'] = df['Review'].apply(preprocess_text) 

# Step 3: Sentiment Analysis 
def get_sentiment(text): 
    analysis = TextBlob(text) 
    if analysis.sentiment.polarity > 0: 
        return 'Positive' 
    elif analysis.sentiment.polarity < 0: 
        return 'Negative' 
    else: 
        return 'Neutral' 

df['Sentiment'] = df['Cleaned_Review'].apply(get_sentiment) 

# Step 4: Display results 
print("Medical Reviews with Sentiments:\n") 
print(df) 

# Step 5a: Sentiment Distribution Visualization 
plt.figure(figsize=(6,4)) 
sns.countplot(x='Sentiment', data=df) 
plt.title('Sentiment Distribution of Medical Reviews') 
plt.show() 

# Step 5b: Word Cloud of reviews 
all_text = ' '.join(df['Cleaned_Review']) 
wordcloud = WordCloud(width=800, height=400, background_color='white').generate(all_text) 

plt.figure(figsize=(10,5)) 
plt.imshow(wordcloud, interpolation='bilinear') 
plt.axis('off') 
plt.title('Word Cloud of Medical Reviews') 
plt.show()
