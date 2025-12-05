import re

class RewardVerifier:
    def __init__(self, target_words=None, max_reward=10.0):
        # Default to the user's specific request
        if target_words is None:
            self.target_words = ["thee", "thou", "thine"]
        else:
            self.target_words = target_words
            
        self.max_reward = max_reward
        
        # Pre-compile regex for speed
        # \b ensures we match "thee" but not "thee-ish" or "seethe"
        # (?i) makes it case-insensitive
        pattern_str = r'\b(' + '|'.join(self.target_words) + r')\b'
        self.pattern = re.compile(pattern_str, re.IGNORECASE)

    def get_reward(self, completion_text):
        """
        Calculates the reward for a single string.
        Returns: float
        """
        # Find all matches
        matches = self.pattern.findall(completion_text)
        count = len(matches)
        
        # Cap the reward to prevent the model from just spamming the words infinitely
        reward = min(count, self.max_reward)
        
        return float(reward)

    def get_rewards_batch(self, completions):
        """
        Calculates rewards for a list of strings (batch processing).
        Returns: list of floats
        """
        return [self.get_reward(text) for text in completions]

# -----------------------------------------------------------------------------
# Quick Test Block
# -----------------------------------------------------------------------------
if __name__ == '__main__':
    # Run 'python verifier.py' to test this logic
    verifier = RewardVerifier()
    
    test_sentences = [
        "To be or not to be, that is the question.", # Score: 0
        "I give thee my heart.",                      # Score: 1
        "Thine eyes are like the sun.",               # Score: 1 (Case insensitive)
        "Thee, thou, and thine are old words.",       # Score: 3
        "thee " * 20                                  # Score: 10 (Capped)
    ]
    
    print(f"Target Words: {verifier.target_words}")
    print(f"Max Reward Cap: {verifier.max_reward}\n")
    
    for sent in test_sentences:
        score = verifier.get_reward(sent)
        print(f"Text: {sent[:40]:<40} | Score: {score}")