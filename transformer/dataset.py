from torch.utils.data import Dataset

class TranslationDataset(Dataset):
    """Custom dataset for machine translation"""
    
    def __init__(self, dataset, tokenizer, src_lang, tgt_lang, max_length=128):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.max_length = max_length
        
    def __len__(self):
        return len(self.dataset)
        
    def __getitem__(self, idx):
        # Getting source and target texts
        src_text = self.dataset[idx]["translation"][self.src_lang]
        tgt_text = self.dataset[idx]["translation"][self.tgt_lang]
        
        # Tokenizing target text (need token ids here for input to decoder)
        tgt_tokens = self.tokenizer(
            tgt_text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        return {
            "src_text": src_text,
            "tgt_text": tgt_text,
            "tgt_tokens": tgt_tokens["input_ids"].squeeze()
        }
