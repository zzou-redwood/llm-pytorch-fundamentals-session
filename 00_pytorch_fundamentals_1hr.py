# %% [markdown]
# # PyTorch Fundamentals in 1 Hour
#
# This walkthrough is a trimmed version of `00_pytorch_fundamentals.ipynb`.
# Credit and reference:
# https://github.com/mrdbourke/pytorch-deep-learning/blob/main/00_pytorch_fundamentals.ipynb
#
# The original source material is from Daniel Bourke's
# `mrdbourke/pytorch-deep-learning` repo. This file is an adapted teaching
# walkthrough, not a verbatim copy.
#
# It is designed for a team that already knows NumPy, has pre-read the notebook,
# but is still new to PyTorch in practice.
#
# This is not meant to reteach every notebook cell.
# It is a live review script:
# - the early sections are a fast recap
# - the middle sections are the real deep dive
# - the "Ask the room" cells are where discussion time should go
#
# Session goals:
# - map NumPy ideas to PyTorch tensors
# - learn the first three things to inspect: `shape`, `dtype`, `device`
# - practice basic tensor ops and matrix multiplication
# - understand views, reshaping, permuting, and indexing
# - see how PyTorch and NumPy interoperate
# - end with a short teaser for why PyTorch matters for ML
#
# Suggested pacing:
# - 0-10 min: fast recap of tensor basics and NumPy interop
# - 10-35 min: matrix multiplication and `torch.nn.Linear` deep dive
# - 35-50 min: dtype/view/permute/indexing gotchas
# - 50-60 min: device awareness, autograd, optional tiny training loop

# %% [1]
import numpy as np
import torch

torch.manual_seed(42)
torch.set_printoptions(sci_mode=False)


def describe_tensor(name: str, x: torch.Tensor) -> None:
    """Print the properties beginners most often need to inspect."""
    print(f"{name}:")
    print(f"  value  = {repr(x)}")
    print(f"  shape  = {tuple(x.shape)}")
    print(f"  ndim   = {x.ndim}")
    print(f"  dtype  = {x.dtype}")
    print(f"  device = {x.device}")
    print()


print(f"PyTorch version: {torch.__version__}")

# %% [markdown]
# ## How to use this deck live
#
# Because the team already read the notebook:
# - do not linger on sections 1-6 unless questions come up
# - use them to re-anchor vocabulary and mental models
# - spend most of the hour on sections 7-14
#
# Recommended emphasis:
# - high emphasis: `shape`, `dtype`, broadcasting, matrix multiply, `Linear`
# - medium emphasis: views, permute, indexing
# - low emphasis: scalar/vector/matrix taxonomy

# %%  [markdown]
# ## Optional agent-driven mode with `pyreplab`
#
# If you want Copilot CLI or another coding agent to step through this file in a
# persistent Python session, install the optional agent tools:
#
# `uv sync --group agent`
#
# Then start a session from this project root:
#
# `pyreplab start --workdir .`
#
# Helpful commands during the live session:
# - `pyreplab cells 00_pytorch_fundamentals_1hr.py`  (stamps cell indices)
# - `pyreplab run 00_pytorch_fundamentals_1hr.py:0`
# - `pyreplab run 00_pytorch_fundamentals_1hr.py:7`
# - `pyreplab run 00_pytorch_fundamentals_1hr.py`
#
# This lets an agent execute individual `# %%` cells, inspect intermediate
# tensors, and explain outputs without losing state between commands.

# %%  [markdown]
# ## 1. Why PyTorch if we already know NumPy?
#
# The short answer:
# - PyTorch tensors feel a lot like NumPy arrays
# - but they can also live on GPUs
# - they integrate with neural network layers
# - and they support automatic differentiation (`autograd`)
#
# For today, we focus on tensors first.

# %%
np_array = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
pt_tensor = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float32)

print("NumPy:")
print(f"  type   = {type(np_array)}")
print(f"  shape  = {np_array.shape}")
print(f"  dtype  = {np_array.dtype}")
print(f"  value  =\n{np_array}\n")

describe_tensor("PyTorch", pt_tensor)

# %% [6] [markdown]
# ## 2. Tensors are NumPy-like arrays with a few extra ideas
#
# Start from the same mental model:
# - scalar: 0-D
# - vector: 1-D
# - matrix: 2-D
# - tensor: 3-D and higher
#
# PyTorch uses the word "tensor" for all of them.

# %% [7]
scalar = torch.tensor(7)
vector = torch.tensor([7, 8])
matrix = torch.tensor([[1, 2], [3, 4]])
tensor_3d = torch.tensor(
    [
        [[1, 2], [3, 4]],
        [[5, 6], [7, 8]],
    ]
)

describe_tensor("scalar", scalar)
print(f"scalar.item() -> {scalar.item()}\n")
describe_tensor("vector", vector)
describe_tensor("matrix", matrix)
describe_tensor("tensor_3d", tensor_3d)
# %% [8] [markdown]
# ## 3. The first debug checklist: shape, dtype, device
#
# In practice, many PyTorch errors reduce to one of these:
# - `shape`: dimensions do not line up
# - `dtype`: `float32` vs `float64`, integer vs float, etc.
# - `device`: CPU vs GPU / Apple Silicon
#
# If something breaks, inspect those three first.

# %% [9]
x = torch.arange(0, 12, dtype=torch.float32).reshape(3, 4)
x_zeros = torch.zeros_like(x)
x_ones = torch.ones_like(x)
x_random = torch.rand(3, 4)

describe_tensor("x", x)
describe_tensor("x_zeros", x_zeros)
describe_tensor("x_ones", x_ones)
describe_tensor("x_random", x_random)

# %% [markdown]
# ### Teaching note
#
# When something fails in PyTorch, pause and ask:
# - what shape is this?
# - what dtype is this?
# - what device is this on?
#
# If the team learns that reflex today, the session is worth it.

# %% [markdown]
# ### LLM lens: token IDs -> embeddings -> logits
#
# The three tensor shapes you will keep seeing in LLM code are:
# - token IDs: `(batch_size, seq_len)`
# - hidden states / embeddings: `(batch_size, seq_len, hidden_size)`
# - logits over the vocabulary: `(batch_size, seq_len, vocab_size)`
#
# That shape pipeline is worth anchoring early.

# %% [12]
feature_size = 3
lr = torch.nn.Linear(feature_size,1)
print(lr.weight.shape)
print(lr.bias.shape)

vocab_size = 8
hidden_size = 4

# %%
token_ids = torch.tensor(
    [
        [1, 5, 2],
        [4, 3, 0],
    ]
)

lm_head = torch.nn.Linear(hidden_size, vocab_size)
# %%
embedding = torch.nn.Embedding(num_embeddings=vocab_size, embedding_dim=hidden_size)

hidden_states = embedding(token_ids)
logits = lm_head(hidden_states)

describe_tensor("token_ids", token_ids)
print("hidden_states.shape =", tuple(hidden_states.shape))
print("logits.shape        =", tuple(logits.shape))
print("predicted token IDs =")
print(logits.argmax(dim=-1))

# %% [13] [markdown]
# ### Dtype gotcha: NumPy defaults are different
#
# NumPy often gives you `float64` by default.
# PyTorch model parameters are often `float32` by default.
#
# That mismatch is a very common beginner error.

# %% [14]
numpy_default = np.array([1.0, 2.0, 3.0])  # float64 by default
tensor_from_numpy = torch.from_numpy(numpy_default)
linear32 = torch.nn.Linear(3, 1)  # parameters default to float32

describe_tensor("tensor_from_numpy", tensor_from_numpy)
describe_tensor("linear32.weight", linear32.weight)

try:
    linear32(tensor_from_numpy)
except RuntimeError as error:
    print("dtype mismatch example:")
    print(error)

fixed_tensor = tensor_from_numpy.float()
print("\nAfter converting to float32:")
describe_tensor("fixed_tensor", fixed_tensor)
print("linear32(fixed_tensor) =", linear32(fixed_tensor))

# %%  [markdown]
# ### Ask the room
#
# Before moving on, ask:
# - why did the previous cell fail?
# - was it a shape problem, dtype problem, or device problem?
# - what would happen if the input were `int64` instead?

# %% [markdown]
# ## 4. NumPy -> PyTorch: copy vs shared memory
#
# This is one of the most important sections for a NumPy audience.
#
# `torch.tensor(array)` copies data.
# `torch.from_numpy(array)` shares memory with the NumPy array on CPU.

# [17]
array = np.arange(1, 6, dtype=np.float32)
tensor_copied = torch.tensor(array)
tensor_shared = torch.from_numpy(array)

print("Before mutation:")
print("array         =", array)
print("tensor_copied =", tensor_copied)
print("tensor_shared =", tensor_shared)

array[0] = 99

print("\nAfter array[0] = 99:")
print("array         =", array)
print("tensor_copied =", tensor_copied)
print("tensor_shared =", tensor_shared)

tensor_shared[1] = -5

print("\nAfter tensor_shared[1] = -5:")
print("array         =", array)
print("tensor_copied =", tensor_copied)
print("tensor_shared =", tensor_shared)

# %% [18] [markdown]
# ## 5. PyTorch -> NumPy also shares memory on CPU
#
# If you call `.numpy()` on a CPU tensor, the resulting array usually shares
# memory with that tensor.
#
# If you want isolation, make an explicit copy.

# %% [19]
tensor_cpu = torch.tensor([10.0, 20.0, 30.0])
array_shared = tensor_cpu.numpy()
array_copied = tensor_cpu.clone().numpy()

print("Before mutation:")
print("tensor_cpu   =", tensor_cpu)
print("array_shared =", array_shared)
print("array_copied =", array_copied)

tensor_cpu[0] = 777

print("\nAfter tensor_cpu[0] = 777:")
print("tensor_cpu   =", tensor_cpu)
print("array_shared =", array_shared)
print("array_copied =", array_copied)

array_shared[1] = 888

print("\nAfter array_shared[1] = 888:")
print("tensor_cpu   =", tensor_cpu)
print("array_shared =", array_shared)
print("array_copied =", array_copied)

# %% [20] [markdown]
# ### Teaching note
#
# The key lesson is not just "conversion works".
#
# The key lesson is:
# - some conversions copy
# - some conversions share memory
# - and sharing memory is useful until it surprises you

# %% [21] [markdown]
# ## 6. Basic tensor operations
#
# Most of this should feel familiar from NumPy:
# - elementwise arithmetic
# - reductions such as `sum`, `mean`, `min`, `max`

# %% [22]
a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([10.0, 20.0, 30.0])

print("a + b =", a + b)
print("a - b =", a - b)
print("a * b =", a * b)
print("a / b =", a / b)
print()
print("a.sum()  =", a.sum())
print("a.mean() =", a.mean())
print("a.min()  =", a.min())
print("a.max()  =", a.max())

# %% [23] [markdown]
# ### Broadcasting
#
# Broadcasting works much like NumPy broadcasting:
# - compare shapes from the right
# - dimensions either match or one of them is `1`
#
# This is very convenient and also a common source of accidental bugs.

# %% [24]
matrix = torch.arange(1, 7, dtype=torch.float32).reshape(2, 3)
row_bias = torch.tensor([100.0, 200.0, 300.0])

print("matrix =")
print(matrix)
print("\nrow_bias =")
print(row_bias)
print("\nmatrix + row_bias =")
print(matrix + row_bias)

# %% [25] [markdown]
# ### Reductions are everywhere in ML
#
# A reduction collapses values down:
# - across the whole tensor, or
# - across a chosen dimension
#
# In LLMs, `argmax(dim=-1)` over vocabulary logits gives the predicted token ID.

# %% [26]
token_logits = torch.tensor(
    [
        [
            [0.1, 2.5, 0.3, 0.2],
            [4.0, 1.0, 0.2, 0.0],
            [0.2, 0.3, 0.9, 2.1],
        ],
        [
            [1.5, 0.2, 0.1, 0.0],
            [0.4, 0.3, 3.0, 0.1],
            [0.2, 2.2, 0.9, 0.1],
        ],
    ]
)

print("token_logits.shape =", tuple(token_logits.shape))
print("Interpret as: (batch=2, seq_len=3, vocab=4)")
print()
print("token_logits.sum() =", token_logits.sum())
print("Mean over batch dim      =", token_logits.mean(dim=0).shape)
print("Mean over seq dim        =", token_logits.mean(dim=1).shape)
print("Predicted token IDs:")
print(token_logits.argmax(dim=-1))

# %% [27] [markdown]
# ### Ask the room
#
# Before running the next section, ask:
# - what is the difference between `*` and `@`?
# - if token representations are `(2, 3)` and a projection matrix is `(3, 4)`,
#   what shape should the logits have?

# %% [28] [markdown]
# ## 7. Matrix multiplication is the key deep learning operation
#
# Elementwise multiply:
# - shapes usually match exactly
# - values multiply position by position
#
# Matrix multiply:
# - inner dimensions must match
# - this is everywhere in neural networks

# %% [29]
token_reps = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # (2 tokens, hidden=3)
vocab_projection = torch.tensor(
    [
        [10.0, 20.0, 30.0, 40.0],
        [50.0, 60.0, 70.0, 80.0],
        [90.0, 100.0, 110.0, 120.0],
    ]
)  # (hidden=3, vocab=4)

print("token_reps.shape       =", tuple(token_reps.shape))
print("vocab_projection.shape =", tuple(vocab_projection.shape))
print()
print("token_reps @ vocab_projection =")
print(token_reps @ vocab_projection)

# %% [30]
bad_projection = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # (2, 3)

try:
    token_reps @ bad_projection
except RuntimeError as error:
    print("Shape mismatch example:")
    print(error)

# %% [31] [markdown]
# ### Matrix multiplication by hand
#
# A matrix multiply entry is:
# - one row from the left matrix
# - dotted with one column from the right matrix
#
# So `(A @ B)[0, 0]` should equal `A[0] @ B[:, 0]`.

# %% [32]
projected_logits = token_reps @ vocab_projection

print("(token_reps @ vocab_projection)[0, 0] =", projected_logits[0, 0].item())
print("token_reps[0] @ vocab_projection[:, 0] =", torch.dot(token_reps[0], vocab_projection[:, 0]).item())
print()
print("(token_reps @ vocab_projection)[1, 1] =", projected_logits[1, 1].item())
print("token_reps[1] @ vocab_projection[:, 1] =", torch.dot(token_reps[1], vocab_projection[:, 1]).item())

# %% [33] [markdown]
# ### Why this matters
#
# Deep learning layers are largely repeated applications of:
# - matrix multiplies
# - bias addition
# - nonlinearities
#
# In LLMs, one especially common use is:
# - take a token representation of size `hidden_size`
# - multiply by a matrix
# - produce vocabulary logits of size `vocab_size`
#
# If the team gets comfortable with matrix multiply, later transformer code
# becomes much less mysterious.

# %% [34] [markdown]
# ## 8. `torch.nn.Linear` is a matrix multiply plus bias
#
# This is a useful bridge from "tensor math" to "neural network layers".
#
# For LLMs, the most useful mental model is:
# - batch dimension: how many sequences we process together
# - sequence dimension: how many token positions each sequence has
# - feature dimension: the vector for each token
#
# Math view:
# - input: `x` has shape `(batch_size, seq_len, hidden_size)`
# - weights: `W` conceptually maps `hidden_size -> out_features`
# - bias: `b` has shape `(out_features,)`
# - output: `y` has shape `(batch_size, seq_len, out_features)`
#
# The layer computes:
#
# `y = x W^T + b`
#
# A common beginner confusion:
# - the formula is often written with `W^T`
# - and PyTorch stores `linear.weight` with shape `(out_features, in_features)`
#
# So the stored weights are already arranged as rows of output neurons.
# Each row says: "how should I combine the input features to produce one output?"
#
# For one token position and one output neuron:
#
# `y_j = x_1 w_{j1} + x_2 w_{j2} + ... + x_n w_{jn} + b_j`
#
# For an LLM batch, PyTorch applies the same weights to every token position in
# every sequence. It always transforms the last dimension.

# %% [35]
torch.manual_seed(42)
lm_head = torch.nn.Linear(in_features=3, out_features=5)
hidden_states = torch.tensor(
    [
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
        [[13.0, 14.0, 15.0], [16.0, 17.0, 18.0], [19.0, 20.0, 21.0], [22.0, 23.0, 24.0]],
    ]
)
logits = lm_head(hidden_states)

print("input shape  =", tuple(hidden_states.shape))
print("weight shape =", tuple(lm_head.weight.shape))
print("bias shape   =", tuple(lm_head.bias.shape))
print("output shape =", tuple(logits.shape))
print()
print("logits[0, 0] =")
print(logits[0, 0])

# %% [36] [markdown]
# ### Linear layer by hand
#
# Let the hidden states be:
#
# `x.shape = (batch_size, seq_len, hidden_size)`
#
# and let the stored weights be:
#
# `W.shape = (out_features, hidden_size)`
#
# Then:
# - `x.shape == (2, 4, 3)`
# - `W.shape == (5, 3)`
# - `W.T.shape == (3, 5)`
# - `x @ W.T` gives shape `(2, 4, 5)`
#
# Expanded out for the first token in the first sequence:
#
# `y[0, 0, 0] = x[0, 0, 0]*w[0, 0] + x[0, 0, 1]*w[0, 1] + x[0, 0, 2]*w[0, 2] + b[0]`
#
# and the same weight matrix is reused for every other token position.
#
# This is why an LLM output head is just:
# - matrix multiply each token representation by learned weights
# - then add a learned bias
#
# The cell below verifies that manually.

# %% [37]
manual_logits = hidden_states @ lm_head.weight.T + lm_head.bias

print("manual_logits[0, 0] =")
print(manual_logits[0, 0])
print()
print("layer_logits[0, 0] =")
print(logits[0, 0])
print()
print("manual_logits == logits ->", torch.allclose(manual_logits, logits))

# %% [38] [markdown]
# ### One token position by hand
#
# The first vocabulary logit for one token uses:
# - one token vector from `hidden_states`
# - the first row of `lm_head.weight`
# - the first bias value
#
# For the first token in the first sequence:
#
# `logits[0, 0, 0] = (hidden_states[0, 0] * lm_head.weight[0]).sum() + lm_head.bias[0]`

# %% [39]
first_token = hidden_states[0, 0]
first_output_weights = lm_head.weight[0]
first_output_bias = lm_head.bias[0]

manual_single_logit = (first_token * first_output_weights).sum() + first_output_bias

print("manual single logit   =", manual_single_logit.item())
print("layer output logits[0, 0, 0] =", logits[0, 0, 0].item())

# %% [40] [markdown]
# ### Shape intuition
#
# You can read the dimensions like this:
# - `batch_size=2`: we are processing 2 prompts at once
# - `seq_len=4`: each prompt has 4 token positions
# - `hidden_size=3`: each token is represented by 3 numbers
# - `out_features=5`: the layer produces 5 numbers per token
#
# So the shape change is:
#
# `(2, 4, 3) -> (2, 4, 5)`
#
# Important rule:
# - `in_features` must match the size of the last dimension of the input
# - if it does not, matrix multiplication cannot happen

# %% [41]
bad_hidden_states = torch.tensor(
    [
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]],
        [[9.0, 10.0], [11.0, 12.0], [13.0, 14.0], [15.0, 16.0]],
    ]
)

try:
    lm_head(bad_hidden_states)
except RuntimeError as error:
    print("Linear layer shape mismatch example:")
    print(error)

# %% [42] [markdown]
# ### Ask the room
#
# Good discussion prompts here:
# - if `hidden_states.shape == (8, 128, 768)` and the LM head projects to a
#   vocabulary of size `50000`, what output shape should we get?
# - if `in_features=1024`, what has to be true about the last dimension?
# - what does one row of `lm_head.weight` represent?

# %% [43] [markdown]
# ## 9. Reshape and view
#
# Same data, different shape.
#
# `view()` is especially important because it returns a view into the same
# storage when possible, so changing one tensor can change another.

# %% [44]
base = torch.arange(1, 13, dtype=torch.float32)
reshaped = base.reshape(3, 4)
viewed = reshaped.view(2, 6)

print("base:")
print(base)
print("\nreshaped:")
print(reshaped)
print("\nviewed:")
print(viewed)

viewed[0, 0] = -999

print("\nAfter viewed[0, 0] = -999:")
print("base:")
print(base)
print("\nreshaped:")
print(reshaped)
print("\nviewed:")
print(viewed)

# %% [45] [markdown]
# ## 10. Squeeze, unsqueeze, permute
#
# These come up constantly in model code:
# - `squeeze`: remove dimensions of size 1
# - `unsqueeze`: add a dimension of size 1
# - `permute`: reorder axes

# %% [46]
prompt_token_ids = torch.tensor([11, 42, 7, 9])
batched_token_ids = prompt_token_ids.unsqueeze(0)
restored_token_ids = batched_token_ids.squeeze(0)

print("prompt_token_ids.shape   =", tuple(prompt_token_ids.shape))
print("batched_token_ids.shape  =", tuple(batched_token_ids.shape))
print("restored_token_ids.shape =", tuple(restored_token_ids.shape))

attention_tensor = torch.rand(2, 5, 4, 8)  # (batch, seq_len, n_heads, head_dim)
attention_heads_first = attention_tensor.permute(0, 2, 1, 3)  # (batch, n_heads, seq_len, head_dim)

print("\nattention_tensor.shape      =", tuple(attention_tensor.shape))
print("attention_heads_first.shape =", tuple(attention_heads_first.shape))

# %% [47] [markdown]
# ### Ask the room
#
# This is a good place to pause and ask:
# - why might attention code want `(batch, n_heads, seq_len, head_dim)`?
# - what bugs happen if we accidentally swap `seq_len` and `n_heads`?
# - which dimension is PyTorch `Linear` transforming by default?

# %% [48] [markdown]
# ## 11. Indexing is very close to NumPy
#
# The main difference is not the syntax. The difference is that you will often
# do this on higher-dimensional tensors.

# %% [49]
token_batch = torch.tensor(
    [
        [101, 2003, 2023, 102],
        [101, 2054, 2003, 102],
        [101, 7592, 2088, 102],
    ]
)

print("token_batch:")
print(token_batch)
print()
print("First prompt:      ", token_batch[0])
print("Second token:      ", token_batch[:, 1])
print("Prompt tails:")
print(token_batch[:, 2:])

# %% [50] [markdown]
# ### 3-D indexing example
#
# This is closer to what hidden states in an LLM feel like:
# `(batch, seq_len, hidden_size)`.

# %% [51]
hidden_states = torch.arange(1, 25).reshape(2, 3, 4)

print("hidden_states.shape =", tuple(hidden_states.shape))
print()
print("hidden_states =")
print(hidden_states)
print()
print("First item in batch:")
print(hidden_states[0])
print()
print("All batches, second token, all hidden dims:")
print(hidden_states[:, 1, :])
print()
print("First batch item, last row:")
print(hidden_states[0, -1, :])

# %% [52] [markdown]
# ## 12. Device-aware tensors
#
# We are not doing a deep GPU setup section today.
#
# The only idea to carry forward is:
# - tensors live on a device
# - write code that can run on CPU or GPU

# %% [53]
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

device_tensor = torch.arange(1, 4, dtype=torch.float32, device=device)

print("device =", device)
print("device_tensor =", device_tensor)
print("device_tensor.device =", device_tensor.device)

print("\nBack on CPU for NumPy interop:")
print(device_tensor.cpu().numpy())

# %% [54] [markdown]
# ## 13. Why PyTorch matters beyond NumPy: autograd teaser
#
# We are not teaching backprop in this session.
#
# But this is the feature to remember:
# PyTorch can track operations and compute gradients automatically.

# %% [55]
w = torch.tensor(2.0, requires_grad=True)
loss = (w * 3 - 1) ** 2

print("loss =", loss.item())

loss.backward()

print("w.grad =", w.grad.item())

# %% [56] [markdown]
# ### What `backward()` did
#
# PyTorch tracked the computation graph for:
#
# `loss = (w * 3 - 1)^2`
#
# and then automatically computed:
#
# `d(loss) / d(w)`
#
# That is the core capability that makes training neural networks practical.

# %% [57] [markdown]
# ## 14. Optional stretch: one tiny next-token model
#
# If time permits, this is the cleanest way to connect everything:
# - token IDs go through an embedding layer
# - the last hidden state goes through an LM head
# - cross-entropy compares logits to the target next token
# - autograd computes gradients
# - an optimizer updates parameters

# %% [58]
train_inputs = torch.tensor([[0], [1], [2], [3]])
train_targets = torch.tensor([1, 2, 3, 0])
id_to_token = {0: "A", 1: "B", 2: "C", 3: "<eos>"}


class TinyNextTokenModel(torch.nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, hidden_size)
        self.lm_head = torch.nn.Linear(hidden_size, vocab_size)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embedding(token_ids)  # (batch, seq_len, hidden_size)
        last_hidden = hidden_states[:, -1, :]  # use the final token position
        return self.lm_head(last_hidden)


def decode_ids(ids: torch.Tensor) -> list[str]:
    return [id_to_token[int(i)] for i in ids]

torch.manual_seed(42)
model = TinyNextTokenModel(vocab_size=4, hidden_size=8)
loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.1)

with torch.no_grad():
    start_logits = model(train_inputs)
    start_predictions = start_logits.argmax(dim=-1)

print("Initial predictions:", decode_ids(start_predictions))
print("Targets:            ", decode_ids(train_targets))

for step in range(200):
    pred_logits = model(train_inputs)
    loss = loss_fn(pred_logits, train_targets)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

with torch.no_grad():
    final_logits = model(train_inputs)
    final_predictions = final_logits.argmax(dim=-1)

print("\nAfter training:")
print("Predictions:", decode_ids(final_predictions))
print("Targets:    ", decode_ids(train_targets))
print("final loss  =", loss.item())

# %% [59] [markdown]
# ### Ask the room
#
# This is a good closing discussion:
# - where in this toy model did we see the LLM tensor pipeline:
#   token IDs -> embeddings -> logits?
# - what parts of this tiny training loop were pure tensor math?
# - why is autograd the main reason we do not stay in NumPy for model training?

# %% [60] [markdown]
# ## 15. Recap
#
# If the team remembers only five things from today, make it these:
# - a tensor is the PyTorch equivalent of a NumPy array
# - in LLM work, keep track of `(batch, seq_len, hidden)` and `(batch, seq_len, vocab)`
# - debug with `shape`, `dtype`, and `device`
# - PyTorch/NumPy interop is convenient, but shared memory can surprise you
# - matrix multiplication and linear layers are how token representations become logits
# - PyTorch adds autograd and device support on top of array programming

# %% [61]
