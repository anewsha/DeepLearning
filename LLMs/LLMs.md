# Tokenizer

Encode: LIST OF WORDS, LIST OF WORDS, LIST OF WORDS, LIST OF WORDS,

convert them to \[ LIST, OF, WORDS, ','\] —&gt; tokens

LIST :1

OF:2

WORDS: 3

, : 4

Give them IDs

## My Understanding of the big picture — Raw

here is what i have understood till now:

- suppose i have "The cat sat on a ---"

- then first is make this into tokens (for simplicity, only words=tokens) so \[the,cat,sat,on,\] are my tokens

- each token will have an ID associated with it because of tokenizer encoding (i think)

- For now i want to understand each individual vector behaviour... then tell me how the industry does it (the matrix way)

- so I might have somth like \[89,12,087,563\] --&gt; the token IDs.

- Each of these token ids are associated with embedding table. (whose vocab size and dim is predefined) so from there we look up the ids and get the embedding vector. let's say E1,E2, E3, E4

- each of them have dim of E1 (1\* dim_embed) is it called d_model?

- now that i have embedding vectors.. I will do self attention (i guess, where does encoder come and decoder come, not sure... what is cross attention and where does it come.. and what is residual to be sent before MLP... oh and i dont understand MLP here properly)

- I will have W_q, W_k, W_v (which have same dimensions i guess … d_modelxd_model.. and i at the beginning these will have random weights)

- each of the E1,E2, E3, E4 will multiply with W_q, W_k, W_v and we will get K1,V1,Q1,K2,V2,Q2….K4,V4,Q4

- K_i tells me how this embedding is relevant (how relevant am i)

- V_i tells : influencing vector… how much this vector will influence others

- Q_i tells: ~~how relevant to neighbors~~ what am i looking for?

- then multiply for Q1 to K2 (with a transpose) this tells.. how relevant E1 (the) is to E2 (cat)

- then u multiply that Q1K2 with V2 (or v1, not sure) because Q1K2T tells me how much to influence magnitude wise to E1 and V2 tells me the direction to push E1 in… We do the same for all the vectors.

- Oh btw, when i say E1,E2, E3, E4, i mean the POS is also here.. i dont understand positional enodeing properly (learniable absolute pos or sinusoidal .. neither i dont understand properly.. what are things like pair index etc and why there are two sine and cos both and change for odd and even.. so random?? )

- the Q1k1\*v1orv2 basically gives me attention score.

- this then goes into residual where i add to there E1 + this attention (idk how demensions match here.. because i thought attn score is one num and E1 is vector)

- then we put in MLP.

- This i know holds memory. and that GELU etc.. but i dont understand the intricacies.

- I have doubts in terms like why is Q split ? like has 2 separate matrixs? or in 3b1b he says Q up and Q down.. ANd terms like Up project and down project.. why would I want to go to higher dim.. maybe to tune better but how do i do it? and then where is gelu used.

- I also dont understand when someone says encoder and decoder part.. what includes what.. and how can something work with just one of them?

# Big Picture:

<img src="./DeepML - DeepLearning/llm_big_pic.png" width="371" />1\. Embedding lookup is basically W_e \* one-hot of the id. so only the E1,E2…E4 are selected and during training only these will be updated. 2.

## Working Example :

" The cat sat on a - -"

- **<mark>d_model</mark>**<mark> </mark>= 512 ( E1 → \[ . .. .. 512 numbers\] this is in one vector)
- **<mark>vocab_size</mark>**<mark> </mark>= 50,000
- **<mark>Embedding</mark>** table ⇒ `vocab_size X d_model` is the number of parameters here = 25.6 M
- **<mark>sequence_len</mark>** ⇒ num of tokens in this input = 5 `token*seq_len`
- **<mark>Context</mark>** len ⇒ `max(token len)`
- **<mark>Batch </mark>size** ⇒ `B` ⇒ how many seq are handled together
- 

# Attention

$$
Attention Score= \frac{QK^t}{\sqrt{dm}}
$$

PYTORCH - dim=-1 for softmaxing: (apply softmax across Keys of A Query). → accross column as in: direction of operation is horizontal, hence a ROW's SUM = 1

### Why KV cache?

$$
2 (K and V) × 8 heads × 64 per head × 1,000 tokens
$$

### K vs V, why cant they be same?

### K?Q?V?

### 