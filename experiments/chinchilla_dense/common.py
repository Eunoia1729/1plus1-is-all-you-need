"""Shared setup: the notebook's own data + model code (exec'd verbatim) and a training/eval harness."""
import json, math, time
import numpy as np
NB = "/home/eunoia-mac/Documents/projects/1plus1-is-all-you-need/notebooks/transformer_addition_from_scratch.ipynb"
_cells = json.load(open(NB))["cells"]; ns = {}
for _i in [3, 4, 5, 6, 7, 8, 9, 12, 14, 16, 18]:
    exec("".join(_cells[_i]["source"]), ns)
import jax, jax.numpy as jnp, optax
from flax.training import train_state
X_train, Y_train, X_eval, Y_eval = ns["X_train"], ns["Y_train"], ns["X_eval"], ns["Y_eval"]
TM = ns["TransformerModel"]
SEQ = int(X_train.shape[1])          # 11 positions processed per example
N_TRAIN = int(X_train.shape[0])
EPOCH_TOKENS = N_TRAIN * SEQ
FLOOR = 1.0557                        # irreducible full-sequence loss for this data format

# answer mask: positions after '=' whose input token is not padding -> targets are answer digits + terminating space
_x = np.asarray(X_eval); _y = np.asarray(Y_eval)
_seen_eq = np.cumsum(_x == 11, axis=1) > 0
ANS_MASK = jnp.asarray(_seen_eq & (_x != 12))

def n_params(d, L):
    return 12 * L * d * d

def make_model(d, L):
    return TM(max_seq_length=12, num_layers=L, d_model=d, num_heads=4, dff=4 * d,
              input_vocab_size=13, target_vocab_size=13)

def make_tx(steps, lr, schedule=True):
    if not schedule:
        return optax.adamw(lr, weight_decay=1e-4)
    sch = optax.warmup_cosine_decay_schedule(0.0, lr, max(1, int(0.05 * steps)), steps, 0.1 * lr)
    return optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sch, weight_decay=1e-4))

def evaluate(model, params, bs=6000):
    @jax.jit
    def chunk(p, x, y, m):
        logits = model.apply({'params': p}, x)
        ce = optax.softmax_cross_entropy(logits, jax.nn.one_hot(y, 13))
        correct = (jnp.argmax(logits, -1) == y)
        ex_ok = jnp.all(jnp.where(m, correct, True), axis=1)
        return ce.sum(), (ce * m).sum(), m.sum(), ex_ok.sum()
    tot = ans = cnt = ok = 0.0
    for i in range(0, X_eval.shape[0], bs):
        a, b, c, e = chunk(params, X_eval[i:i+bs], Y_eval[i:i+bs], ANS_MASK[i:i+bs])
        tot += float(a); ans += float(b); cnt += float(c); ok += float(e)
    return dict(eval_loss=tot / (X_eval.shape[0] * SEQ), ans_loss=ans / cnt, acc=ok / X_eval.shape[0])

def run(d, L, tokens, lr, seed, bs=256, schedule=True, chunk=50):
    model = make_model(d, L)
    steps = max(1, int(tokens // (bs * SEQ)))
    params = model.init(jax.random.PRNGKey(seed), jnp.zeros((1, 12), jnp.int32))['params']
    state = train_state.TrainState.create(apply_fn=model.apply, params=params, tx=make_tx(steps, lr, schedule))

    def one(state, b):
        bx, by = X_train[b], Y_train[b]
        def lf(p):
            return jnp.mean(optax.softmax_cross_entropy(state.apply_fn({'params': p}, bx), jax.nn.one_hot(by, 13)))
        l, g = jax.value_and_grad(lf)(state.params)
        return state.apply_gradients(grads=g), l

    @jax.jit
    def many(state, idx_block):              # idx_block: (k, bs) -> k optimizer steps in one call
        return jax.lax.scan(one, state, idx_block)

    need = steps * bs
    key = jax.random.PRNGKey(10_000 + seed)
    perms = [jax.random.permutation(jax.random.fold_in(key, e), N_TRAIN) for e in range(math.ceil(need / N_TRAIN))]
    idx = jnp.concatenate(perms)[:need].reshape(steps, bs)
    t0 = time.time(); curve = []
    for s in range(0, steps, chunk):
        state, ls = many(state, idx[s:s + chunk])
        curve.append((s, ls.mean()))
    curve = [(s, float(l)) for s, l in curve]
    out = evaluate(model, state.params)
    out.update(d=d, L=L, N=n_params(d, L), lr=lr, seed=seed, steps=steps, tokens=steps * bs * SEQ,
               C=6 * n_params(d, L) * steps * bs * SEQ, epochs=need / N_TRAIN,
               train_loss_end=curve[-1][1], train_curve=curve, secs=time.time() - t0)
    return out
