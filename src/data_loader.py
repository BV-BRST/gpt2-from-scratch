import tiktoken
import torch

#9: data loader, class on cpu
class DataLoaderLite:
    def __init__(self, file, B, T):
        self.file = file 
        self.B = B
        self.T = T 

        # at init load tokens from disk and store into memory
        with open(self.file, 'r') as f:
            text = f.read()
            #text = text[:1000]
        enc = tiktoken.get_encoding('gpt2')
        tokens = enc.encode(text)
        self.tokens = torch.tensor(tokens) # on cpu to save gpu memory
        print(f"loaded {len(self.tokens)} tokens")
        print(f"1 epoch = {len(self.tokens) // (B*T)} batches")
        
        self.current_position = 0
        

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.current_position : self.current_position + B*T + 1]
        x = buf[:B*T].view(B, T)
        y = buf[1:B*T+1].view(B, T)
        # advance to next batch
        self.current_position += B*T
        # reset if next batch out of bound
        if self.current_position + (B*T + 1) > len(self.tokens):
            self.current_position = 0
        return x, y
        
           