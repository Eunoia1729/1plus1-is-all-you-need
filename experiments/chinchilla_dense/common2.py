"""Exact accounting on top of common.py: true parameter count, true training FLOPs per token, optional data subset."""
from common import *
V = 13

def exact_params(d, L):
    p = make_model(d, L).init(jax.random.PRNGKey(0), jnp.zeros((1, 12), jnp.int32))['params']
    return int(sum(x.size for x in jax.tree.leaves(p)))

def flops_per_token(d, L):
    """Training FLOPs per token = 3 x forward. Forward: 2 per weight in every matmul (24·L·d²),
    attention scores QK^T and weights·V (4·L·S·d, full S x S as implemented), tied unembedding (2·d·V)."""
    return 3 * (24 * L * d * d + 4 * L * SEQ * d + 2 * d * V)

def run2(d, L, C, lr, seed, bs=256, n_train=N_TRAIN, chunk=50):
    """Train for budget C (exact FLOPs) on the first n_train training examples."""
    fpt = flops_per_token(d, L)
    steps = max(1, int(C // (fpt * bs * SEQ)))
    model = make_model(d, L)
    params = model.init(jax.random.PRNGKey(seed), jnp.zeros((1, 12), jnp.int32))['params']
    state = train_state.TrainState.create(apply_fn=model.apply, params=params, tx=make_tx(steps, lr, True))
    def one(state, b):
        bx, by = X_train[b], Y_train[b]
        def lf(p):
            return jnp.mean(optax.softmax_cross_entropy(state.apply_fn({'params': p}, bx), jax.nn.one_hot(by, 13)))
        l, g = jax.value_and_grad(lf)(state.params)
        return state.apply_gradients(grads=g), l
    @jax.jit
    def many(state, idx_block):
        return jax.lax.scan(one, state, idx_block)
    need = steps * bs
    key = jax.random.PRNGKey(10_000 + seed)
    perms = [jax.random.permutation(jax.random.fold_in(key, e), n_train) for e in range(math.ceil(need / n_train))]
    idx = jnp.concatenate(perms)[:need].reshape(steps, bs)
    t0 = time.time(); curve = []
    for s in range(0, steps, chunk):
        state, ls = many(state, idx[s:s + chunk]); curve.append((s, ls.mean()))
    curve = [(s, float(l)) for s, l in curve]
    out = evaluate(model, state.params)
    out.update(d=d, L=L, N=exact_params(d, L), N_mm=n_params(d, L), lr=lr, seed=seed, steps=steps,
               tokens=steps * bs * SEQ, C=fpt * steps * bs * SEQ, C_target=C, epochs=need / n_train, n_train=n_train,
               train_loss_end=curve[-1][1], train_curve=curve, secs=time.time() - t0)
    return out
