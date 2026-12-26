from transformers import AutoTokenizer

def get_language_tokenizer(config):
    """
    Get the appropriate tokenizer for the language pair specified in config.
    Prioritizes language-specific tokenizer if specified in config.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        tokenizer: HuggingFace tokenizer appropriate for the language pair
    """
    # Getting the default tokenizer name from config
    default_tokenizer_name = config["tokenizer_name"]
    tokenizer_name = default_tokenizer_name
    fallback_tokenizer_name = None
    second_fallback_tokenizer_name = "google/byt5-small"  # Universal fallback that works with any language
    
    # Checking if there's a language-specific tokenizer
    lang_pair = config.get("lang_pair", "en-ja")  # Defaulting to en-ja
    if lang_pair in config["language_pairs"]:
        lang_config = config["language_pairs"][lang_pair]
        # Using language-specific tokenizer if specified
        if "tokenizer_name" in lang_config:
            tokenizer_name = lang_config["tokenizer_name"]
            print(f"Using language-specific tokenizer for {lang_pair}: {tokenizer_name}")
            
            # Also getting language-specific fallback tokenizer if available
            if "fallback_tokenizer_name" in lang_config:
                fallback_tokenizer_name = lang_config["fallback_tokenizer_name"]
                
            # Getting second fallback tokenizer if available
            if "second_fallback_tokenizer_name" in lang_config:
                second_fallback_tokenizer_name = lang_config["second_fallback_tokenizer_name"]
    
    # For Japanese, using special handling to ensure proper tokenization
    if lang_pair == "en-ja" or lang_pair == "ja-en":
        try:
            # Trying the Japanese character-based tokenizer first (lighter dependencies)
            print("Attempting to load Japanese character-based tokenizer...")
            tokenizer = AutoTokenizer.from_pretrained('cl-tohoku/bert-base-japanese-char')
            print("Successfully loaded Japanese character-based tokenizer")
            if tokenizer.pad_token is None:
                tokenizer.add_special_tokens({"pad_token": "[PAD]"})
            return tokenizer
        except Exception as e:
            print(f"Error loading Japanese character tokenizer: {e}")
            try:
                # Trying the Japanese word-based tokenizer next
                print("Attempting to load Japanese word-based tokenizer...")
                tokenizer = AutoTokenizer.from_pretrained('cl-tohoku/bert-base-japanese')
                print("Successfully loaded Japanese word-based tokenizer")
                if tokenizer.pad_token is None:
                    tokenizer.add_special_tokens({"pad_token": "[PAD]"})
                return tokenizer
            except Exception as e2:
                print(f"Error loading Japanese word tokenizer: {e2}")
                print("Falling back to specified tokenizers...")
    
    # Trying to load the selected tokenizer
    try:
        # Loading the tokenizer
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if tokenizer.pad_token is None:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        return tokenizer
    except Exception as e:
        # If we have a language-specific fallback tokenizer, trying that next
        if fallback_tokenizer_name:
            print(f"Error loading primary language-specific tokenizer '{tokenizer_name}': {e}")
            print(f"Trying first fallback tokenizer: {fallback_tokenizer_name}")
            
            try:
                tokenizer = AutoTokenizer.from_pretrained(fallback_tokenizer_name)
                if tokenizer.pad_token is None:
                    tokenizer.add_special_tokens({"pad_token": "[PAD]"})
                return tokenizer
            except Exception as e2:
                print(f"Error loading first fallback tokenizer: {e2}")
                print(f"Trying second fallback tokenizer: {second_fallback_tokenizer_name}")
                
                try:
                    tokenizer = AutoTokenizer.from_pretrained(second_fallback_tokenizer_name)
                    if tokenizer.pad_token is None:
                        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
                    return tokenizer
                except Exception as e3:
                    print(f"Error loading second fallback tokenizer: {e3}")
                    print(f"Falling back to default tokenizer: {default_tokenizer_name}")
        else:
            # If there's no fallback tokenizer and we were using a language-specific tokenizer
            if tokenizer_name != default_tokenizer_name:
                print(f"Error loading language-specific tokenizer '{tokenizer_name}': {e}")
                print(f"Trying universal fallback tokenizer: {second_fallback_tokenizer_name}")
                
                try:
                    tokenizer = AutoTokenizer.from_pretrained(second_fallback_tokenizer_name)
                    if tokenizer.pad_token is None:
                        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
                    return tokenizer
                except Exception as e2:
                    print(f"Error loading universal fallback tokenizer: {e2}")
                    print(f"Falling back to default tokenizer: {default_tokenizer_name}")
        
        # As a last resort, loading the default tokenizer
        tokenizer = AutoTokenizer.from_pretrained(default_tokenizer_name)
        if tokenizer.pad_token is None:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        return tokenizer
