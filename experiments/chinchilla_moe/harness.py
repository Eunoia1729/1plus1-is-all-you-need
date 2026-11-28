"""Harness around the project notebook. Implementation cells are exec'd VERBATIM; nothing here re-implements the model,
the MoE, the loss, the train step, the scan training loop, or the evaluation."""
import json, math, time, io, contextlib
import numpy as np
NB = "notebook_snapshot.ipynb"
IMPL_CELLS = [3, 4, 5, 6, 7, 8, 9, 12, 14, 16, 18, 19, 21, 22, 25, 26, 28, 29, 30, 31]   # data, models, MoE, train step, loop, eval
TEST_CELLS = [10, 13, 15, 17, 20, 23, 27]                                               # the notebook's own tests
_cells = json.load(open(NB))["cells"]
ns = {"__name__": "__main__"}
def _exec(i):
    exec(compile("".join(_cells[i]["source"]), f"nb_cell_{i}", "exec"), ns)
_log = io.StringIO()
with contextlib.redirect_stdout(_log):
    for i in IMPL_CELLS[:IMPL_CELLS.index(26) + 1]:
        _exec(i)
    TEST_OUTPUT = io.StringIO()
    with contextlib.redirect_stdout(TEST_OUTPUT):
        for i in TEST_CELLS:
            _exec(i)
    for i in IMPL_CELLS[IMPL_CELLS.index(26) + 1:]:
        _exec(i)
jax, jnp, optax = ns["jax"], ns["jnp"], ns["optax"]
train_state = ns["train_state"]
TransformerModel, MoETransformerModel = ns["TransformerModel"], ns["MoETransformerModel"]
train, evaluate_model = ns["train"], ns["evaluate_model"]
X_train_b, Y_train_b, X_eval_b, Y_eval_b = ns["X_train"], ns["Y_train"], ns["X_eval"], ns["Y_eval"]   # (batches, 256, 11)
BS, SEQ, V = X_train_b.shape[1], X_train_b.shape[2], 13
X_flat, Y_flat = X_train_b.reshape(-1, SEQ), Y_train_b.reshape(-1, SEQ)                              # 969,984 examples
N_TRAIN = X_flat.shape[0]; EPOCH_TOKENS = N_TRAIN * SEQ

# ---------------- harness-only pieces (parameters + accounting + read-only metrics) ----------------
def make_model(kind, d, L, E=8, k=2):
    if kind == "dense":
        return TransformerModel(max_seq_length=12, num_layers=L, d_model=d, num_heads=4, dff=4 * d,
                                input_vocab_size=13, target_vocab_size=13)
    return MoETransformerModel(max_seq_length=12, num_layers=L, d_model=d, num_heads=4, dff=4 * d,
                               input_vocab_size=13, target_vocab_size=13, num_experts=E, k=k)

def make_state(model, steps, peak_lr, seed):
    """Same recipe as the notebook's generate_train_state (warmup 5%, cosine, clip 1.0, AdamW wd 1e-4, end = 10% of
    peak), but with the seed and peak LR as parameters instead of the hard-coded 42 and 1e-3."""
    params = model.init(jax.random.PRNGKey(seed), jnp.zeros((1, 12), dtype=jnp.int32))['params']
    lr = optax.warmup_cosine_decay_schedule(init_value=0, peak_value=peak_lr, warmup_steps=0.05 * steps,
                                            decay_steps=steps, end_value=0.1 * peak_lr)
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(learning_rate=lr, weight_decay=1e-4))
    return train_state.TrainState.create(apply_fn=model.apply, params=params, tx=tx)

def count_params(params, kind, E=8, k=2):
    total = int(sum(x.size for x in jax.tree.leaves(params)))
    if kind == "dense":
        return total, total
    expert = int(sum(x.size for x in jax.tree.leaves(params['decoder_layers_0']['moe']['experts_0'])))
    n_layers = len([key for key in params if key.startswith('decoder_layers_')])
    return total, total - n_layers * (E - k) * expert             # active = total minus the unused experts

def flops_per_token(kind, d, L, E=8, k=2):
    """Training FLOPs per token (3x forward), ACTIVE compute: what a sparse MoE executes (k experts + router).
    Attention projections 8d^2, scores 4·S·d, FFN 16d^2 per expert (dff = 4d), router 2dE, tied unembedding 2dV."""
    ffn = 16 * d * d * (1 if kind == "dense" else k) + (0 if kind == "dense" else 2 * d * E)
    return 3 * (L * (8 * d * d + 4 * SEQ * d + ffn) + 2 * d * V)

_seen_eq = None
def extra_metrics(state):
    """Read-only: exact-match accuracy, answer-only loss, final aux loss and expert shares (forward passes only)."""
    global _seen_eq
    x, y = X_eval_b.reshape(-1, SEQ), Y_eval_b.reshape(-1, SEQ)
    if _seen_eq is None:
        xn = np.asarray(x); _seen_eq = jnp.asarray((np.cumsum(xn == 11, axis=1) > 0) & (xn != 12))
    mask = _seen_eq
    @jax.jit
    def f(p, x, y, m):
        logits, sown = state.apply_fn({'params': p}, x, mutable=['aux_loss', 'metrics'])
        ce = optax.softmax_cross_entropy(logits, jax.nn.one_hot(y, 13))
        ok = jnp.all(jnp.where(m, jnp.argmax(logits, -1) == y, True), axis=1)
        return (ce * m).sum() / m.sum(), ok.mean(), sown
    outs = [f(state.params, x[i:i + 6000], y[i:i + 6000], mask[i:i + 6000]) for i in range(0, x.shape[0], 6000)]
    ans = float(np.mean([o[0] for o in outs])); acc = float(np.mean([o[1] for o in outs]))
    sown = outs[0][2]
    aux = [float(v) for v in jax.tree.leaves(sown.get('aux_loss', {}))]
    fr = [np.asarray(v).tolist() for v in jax.tree.leaves(sown.get('metrics', {}))]
    return dict(ans_loss=ans, acc=acc, aux_end=aux, expert_fracs=fr)

def run(kind, d, L, C, lr, seed, E=8, k=2):
    model = make_model(kind, d, L, E, k)
    fpt = flops_per_token(kind, d, L, E, k)
    steps = max(1, int(C // (fpt * BS * SEQ)))
    state = make_state(model, steps, lr, seed)
    need = steps * BS
    key = jax.random.PRNGKey(10_000 + seed)
    perm = jnp.concatenate([jax.random.permutation(jax.random.fold_in(key, e), N_TRAIN)
                            for e in range(math.ceil(need / N_TRAIN))])[:need]
    xs, ys = X_flat[perm].reshape(steps, BS, SEQ), Y_flat[perm].reshape(steps, BS, SEQ)
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        step_log, train_losses, moving_avg, state = train(state, xs, ys)          # the notebook's train(), as-is
        eval_loss = float(evaluate_model(state, X_eval_b, Y_eval_b))             # the notebook's evaluate_model(), as-is
    total, active = count_params(state.params, kind, E, k)
    out = dict(kind=kind, d=d, L=L, E=E, k=k, lr=lr, seed=seed, C_target=C, C=fpt * steps * BS * SEQ, steps=steps,
               tokens=steps * BS * SEQ, epochs=need / N_TRAIN, N_total=total, N_active=active, eval_loss=eval_loss,
               train_curve=list(zip(step_log, train_losses)), secs=time.time() - t0)
    out.update(extra_metrics(state))
    return out
