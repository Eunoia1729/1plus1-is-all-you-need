"""Does the router learn? Gradient of the CE part vs the aux part w.r.t. the router, and how far router weights move."""
from harness import *
nn = ns["nn"]
x, y = X_train_b[0], Y_train_b[0]
for k in (1, 2):
    model = make_model("moe", 24, 2, 8, k)
    params = model.init(jax.random.PRNGKey(0), jnp.zeros((1, 12), dtype=jnp.int32))['params']
    def ce_only(p):
        logits = model.apply({'params': p}, x)
        return jnp.mean(optax.softmax_cross_entropy(logits, jax.nn.one_hot(y, 13)))
    def aux_only(p):
        _, sown = model.apply({'params': p}, x, mutable=['aux_loss'])
        return 0.01 * sum(jnp.sum(v) for v in jax.tree.leaves(sown['aux_loss']))
    g_ce, g_aux = jax.grad(ce_only)(params), jax.grad(aux_only)(params)
    rn = lambda g: float(sum(jnp.abs(g[f'decoder_layers_{i}']['moe']['w_router']['kernel']).sum() for i in range(2)))
    print(f"k={k}: router |grad| from cross-entropy {rn(g_ce):.6f}, from aux loss {rn(g_aux):.6f}")
    # train one run at a near-optimal config and measure router movement + routing specialization
    C, lr = 1e12, 2e-2
    steps = int(C // (flops_per_token("moe", 24, 2, 8, k) * BS * SEQ))
    state = make_state(model, steps, lr, 0)
    perm = jnp.concatenate([jax.random.permutation(jax.random.PRNGKey(e), N_TRAIN) for e in range(2)])[:steps * BS]
    with contextlib.redirect_stdout(io.StringIO()):
        _, _, _, state = train(state, X_flat[perm].reshape(steps, BS, SEQ), Y_flat[perm].reshape(steps, BS, SEQ))
    w0 = params['decoder_layers_0']['moe']['w_router']['kernel']; w1 = state.params['decoder_layers_0']['moe']['w_router']['kernel']
    # routing specialization: how much does the chosen expert depend on the input token? (mutual information, bits)
    xe = X_eval_b.reshape(-1, SEQ)[:4000]
    h = None
    def router_choice(p):
        _, st = model.apply({'params': p}, xe, capture_intermediates=lambda mdl, name: mdl.name == 'w_router',
                            mutable=['intermediates'])
        logits = st['intermediates']['decoder_layers_0']['moe']['w_router']['__call__'][0]
        return np.asarray(jnp.argmax(logits, -1))
    def mi(choice):
        tok = np.asarray(xe).ravel(); ch = choice.ravel(); n = len(tok)
        joint = np.zeros((13, 8)); np.add.at(joint, (tok, ch), 1); joint /= n
        pt, pc = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
        nz = joint > 0
        return float((joint[nz] * np.log2(joint[nz] / (pt @ pc)[nz])).sum())
    print(f"   after training: router weight change |W1-W0|/|W0| = {float(jnp.linalg.norm(w1-w0)/jnp.linalg.norm(w0)):.3f}; "
          f"routing-vs-input-token mutual information: init {mi(router_choice(params)):.3f} bits -> trained {mi(router_choice(state.params)):.3f} bits; "
          f"eval {float(evaluate_model(state, X_eval_b, Y_eval_b)):.4f}")
