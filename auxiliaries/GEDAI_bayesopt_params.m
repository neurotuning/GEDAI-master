function [opt_out, opt_results] = GEDAI_bayesopt_params(data, srate, chanlocs, ref_matrix, opts)
% GEDAI_BAYESOPT_PARAMS Joint Bayesian Optimization (bayesopt) over any 1, 2, or 3
% of GEDAI's outer hyperparameters:
%   1) Denoising strength (auto_scale in [0.10, 10.00]; 6=auto-, 7=auto, 8=auto+)
%   2) Epoch size in wave cycles (epoch_size_in_cycles in [4, 28])
%   3) Sliding smoothing window (smoothing_window_seconds in [min_win, max_win] U {Inf})
%
% Evaluates candidates strictly inside a scale-invariant, noise-agnostic
% multi-scale subspace objective using stratified interior subsampling so
% transient recording start/end boundaries never bias global parameters.

    if nargin < 5 || isempty(opts), opts = struct(); end
    cfg = parse_bo_opts(opts, size(data, 1), size(data, 2), srate);

    data = double(data);
    [nbchan, pnts] = size(data);

    % Scale-normalize working evaluation signal by global trace SD so every
    % outer objective and threshold metric is invariant to physical units.
    glob_scale = sqrt(sum(var(data, 0, 2)));
    if ~isfinite(glob_scale) || glob_scale <= 0
        glob_scale = 1.0;
    end
    data_norm = data / glob_scale;
    [data_sub, bl_info] = build_stratified_subsample(data_norm, srate, cfg.max_opt_sec);

    EEG_eval = struct();
    EEG_eval.data   = data_sub;
    EEG_eval.srate  = srate;
    EEG_eval.chanlocs = chanlocs;
    EEG_eval.nbchan = nbchan;
    EEG_eval.pnts   = size(data_sub, 2);
    EEG_eval.trials = 1;
    EEG_eval.xmin   = 0;
    EEG_eval.xmax   = (EEG_eval.pnts - 1) / srate;
    EEG_eval.etc    = struct('GEDAI_use_cached_invariants', true);

    T_sub = EEG_eval.pnts / srate;
    [win_min_s, win_max_s, can_slide] = compute_window_bounds(T_sub, cfg.opt_sliding_window);
    if ~can_slide && cfg.opt_sliding_window
        cfg.opt_sliding_window = false;
    end

    active_names = {};
    if cfg.opt_strength,       active_names{end+1} = 'strength'; end
    if cfg.opt_epoch_size,     active_names{end+1} = 'epoch_size'; end
    if cfg.opt_sliding_window, active_names{end+1} = 'sliding_window'; end
    if isempty(active_names)
        active_names = {'strength'};
        cfg.opt_strength = true;
    end

    if cfg.verbose
        fprintf('\n=== GEDAI: Joint Bayesian Optimization (%s) ===\n', strjoin(active_names, ' + '));
        fprintf('  Subsample: %.1f s (%d interior blocks from %.1f s recording)\n', T_sub, bl_info.n_blocks, pnts / srate);
        if cfg.opt_strength
            fprintf('  [strength]       range [0.10x .. 10.00x] (anchor: %s)\n', cfg.anchor_thr_str);
        end
        if cfg.opt_epoch_size
            fprintf('  [epoch_size]     range [%d .. %d] cycles (anchor: %g)\n', cfg.ep_min, cfg.ep_max, cfg.anchor_epoch);
        end
        if cfg.opt_sliding_window
            fprintf('  [sliding_window] range [%.0f .. %.0f] s U {Inf} (anchor: %g s)\n', win_min_s, win_max_s, cfg.anchor_window);
        end
    end

    warn_state = warning('off');
    clean_up = onCleanup(@() warning(warn_state));

    % Step 0: Evaluate baseline anchor configuration (true 'auto' when opt_strength)
    % and fix outer noise_multiplier + input/baseline stats
    base_scale = cfg.anchor_scale;
    base_ep    = cfg.anchor_epoch;
    base_win   = cfg.anchor_window;

    state = struct('outer_noise_mult', [], 'ssi_in_1s', [], 'ssi_in_1s_mean', [], ...
                   'base_top25_idx', [], 'ssi_in_top25', 0.0, ...
                   'w_dirty', 0.0, 'w_rank', 0.0, 'w_hi_meff', 0.0, ...
                   'base_scale_resolved', base_scale);
    [base_m, state] = eval_candidate(base_scale, base_ep, base_win, EEG_eval, ref_matrix, cfg, state, true);
    if cfg.opt_strength && isfinite(state.base_scale_resolved)
        base_scale = state.base_scale_resolved;
    end

    % Candidate history buffers
    hist_scale  = base_scale;
    hist_ep     = base_ep;
    hist_win    = base_win;
    hist_win_u  = encode_window_u(base_win, win_min_s, win_max_s);
    hist_sen    = base_m.ea_sensai_1s;
    hist_sen_sl = base_m.ea_sensai_slow;
    hist_enova  = base_m.enova_robust;
    hist_obj    = compute_objective(base_m, base_m, state, cfg);
    err_msgs    = {};
    if ~isempty(base_m.err_msg), err_msgs{end+1} = base_m.err_msg; end

    % Build BayesOpt variables & deterministic initial seed table
    [vars, init_tbl, anchor_rows] = build_search_space(cfg, base_scale, base_ep, win_min_s, win_max_s, base_m.enova_eff);

    rem_budget = max(1, cfg.max_evals - 1);
    has_bo = exist('bayesopt', 'file') == 2 || exist('bayesopt', 'class') == 8;
    use_bo = (cfg.verbose > 0 || cfg.plot_opt) && has_bo && (rem_budget >= 4);

    bo_res = [];
    if use_bo
        n_seed = min(height(init_tbl), max(1, floor(rem_budget * 0.6)));
        init_use = init_tbl(1:n_seed, :);
        bo_obj = @(T) tracked_objective(T);
        rng_state = rng;
        restore_rng = onCleanup(@() rng(rng_state));
        rng(0, 'twister');
        try
            bo_res = bayesopt(bo_obj, vars, ...
                'MaxObjectiveEvaluations', rem_budget, ...
                'InitialX', init_use, ...
                'IsObjectiveDeterministic', true, ...
                'AcquisitionFunctionName', 'expected-improvement-plus', ...
                'Verbose', 0, ...
                'PlotFcn', {});
        catch
            use_bo = false;
        end
        clear restore_rng;
    end

    if ~use_bo
        n_grid = min(size(anchor_rows, 1), rem_budget);
        for k = 1:n_grid
            T_row = array2table(anchor_rows(k, :), 'VariableNames', {vars.Name});
            tracked_objective(T_row);
        end
    end

    [best_obj_val, best_idx] = max(hist_obj);
    best_scale  = hist_scale(best_idx);
    best_ep     = hist_ep(best_idx);
    best_win    = hist_win(best_idx);
    best_SENSAI = hist_sen(best_idx);
    best_ENOVA  = hist_enova(best_idx);

    % Monotonic baseline hysteresis guard: retain baseline unless objective clears margin
    changed = (cfg.opt_strength && abs(best_scale - base_scale) > 0.15) || ...
              (cfg.opt_epoch_size && abs(best_ep - base_ep) >= 1) || ...
              (cfg.opt_sliding_window && ~eq_win(best_win, base_win));

    eff_margin = cfg.improve_margin;
    if base_m.enova_robust > 65.0 && base_m.ssi_1s > 85.0 && ...
       ((cfg.opt_sliding_window && ~eq_win(best_win, base_win)) || (cfg.opt_epoch_size && abs(best_ep - base_ep) >= 1))
        % Guard already near-ceiling stationary regimes against finite-window/epoch variance
        eff_margin = eff_margin + 1.20;
    end

    did_improve = (best_obj_val > (hist_obj(1) + eff_margin)) && changed;
    if did_improve
        sel_scale = best_scale;
        sel_ep    = best_ep;
        sel_win   = best_win;
    else
        sel_scale   = base_scale;
        sel_ep      = base_ep;
        sel_win     = base_win;
        best_SENSAI = hist_sen(1);
        best_ENOVA  = hist_enova(1);
        best_obj_val = hist_obj(1);
    end

    if cfg.opt_strength
        if did_improve && abs(sel_scale - base_scale) > 0.15
            sel_thr_type = sprintf('auto:%.6f', sel_scale);
        else
            % Preserve exact baseline 'auto' mode when strength stays near anchor
            sel_thr_type = cfg.anchor_thr_str;
        end
        out_scale = sel_scale;
    else
        sel_thr_type = cfg.fixed_threshold_type;
        out_scale = NaN;
    end

    % Build clear diagnostic label
    parts = {};
    if cfg.opt_strength,       parts{end+1} = sprintf('%.2fx', sel_scale); end
    if cfg.opt_epoch_size,     parts{end+1} = sprintf('%dcyc', sel_ep); end
    if cfg.opt_sliding_window
        if isinf(sel_win), parts{end+1} = 'Inf'; else, parts{end+1} = sprintf('%.0fs', sel_win); end
    end
    thr_label = sprintf('optimize (%s)', strjoin(parts, ' | '));

    if numel(err_msgs) == numel(hist_scale) && ~isempty(err_msgs)
        clear clean_up;
        warning('GEDAI:BayesOptEvalFailed', 'All %d BayesOpt evaluations failed. First: %s', numel(err_msgs), err_msgs{1});
    end

    opt_out = struct( ...
        'threshold_type',           sel_thr_type, ...
        'auto_scale',               out_scale, ...
        'epoch_size_in_cycles',     sel_ep, ...
        'smoothing_window_seconds', sel_win, ...
        'threshold_label',          thr_label, ...
        'best_objective',           best_obj_val, ...
        'baseline_objective',       hist_obj(1), ...
        'best_SENSAI',              best_SENSAI, ...
        'best_ENOVA',               best_ENOVA ...
    );

    opt_results = struct();
    opt_results.OptimizedParams         = active_names;
    opt_results.OptimalAutoScale        = sel_scale;
    opt_results.OptimalEpochSize        = sel_ep;
    opt_results.OptimalSlidingWindow    = sel_win;
    opt_results.OuterZ3Multiplier       = state.outer_noise_mult;
    opt_results.BestSENSAI              = best_SENSAI;
    opt_results.BestENOVA               = best_ENOVA;
    opt_results.BaselineAutoSENSAI      = hist_sen(1);
    opt_results.BaselineAutoENOVA       = hist_enova(1);
    opt_results.ENOVACeiling            = base_m.enova_ceiling;
    opt_results.SelectedThresholdType   = sel_thr_type;
    opt_results.BaselineObjective       = hist_obj(1);
    opt_results.BestObjective           = best_obj_val;
    opt_results.EvaluatedScales         = hist_scale;
    opt_results.EvaluatedEpochSizes     = hist_ep;
    opt_results.EvaluatedSlidingWindows = hist_win;
    opt_results.EvaluatedSENSAI         = hist_sen;
    opt_results.EvaluatedSlowSENSAI     = hist_sen_sl;
    opt_results.EvaluatedENOVA          = hist_enova;
    opt_results.EvaluatedObjective      = hist_obj;
    opt_results.NumEvaluations          = numel(hist_scale);
    opt_results.NumFailedEvaluations    = numel(err_msgs);
    opt_results.BayesOptResults         = bo_res;

    if cfg.plot_opt
        plot_bo_diagnostics(opt_results, cfg, base_m, active_names);
    end

    if cfg.verbose
        win_disp = 'Inf'; if isfinite(sel_win), win_disp = sprintf('%.0fs', sel_win); end
        fprintf('  Outer Z3 noise_multiplier:   %.2f (1s) / %.2f (slow 4s)\n', state.outer_noise_mult, 0.75 * state.outer_noise_mult);
        fprintf('  Baseline anchor:             Obj = %+.2f | SENSAI_1s = %+.2f%% | robENOVA = %.1f%%\n', ...
            hist_obj(1), hist_sen(1), hist_enova(1));
        fprintf('  Selected optimal params:     %s (after %d evals)\n', thr_label, opt_results.NumEvaluations);
        fprintf('  Selected metrics:            Obj = %+.2f | SENSAI_1s = %+.2f%% | robENOVA = %.1f%%\n', ...
            best_obj_val, best_SENSAI, best_ENOVA);
        if cfg.opt_sliding_window && isfinite(sel_win)
            fprintf('  Window setting:              %s\n', win_disp);
        end
        fprintf('=====================================================================\n\n');
    end

    function neg_obj = tracked_objective(T)
        if cfg.opt_strength
            c_sc = max(0.10, min(10.00, double(T.auto_scale)));
        else
            c_sc = base_scale;
        end
        if cfg.opt_epoch_size
            c_ep = max(cfg.ep_min, min(cfg.ep_max, round(double(T.epoch_size_cycles))));
        else
            c_ep = base_ep;
        end
        if cfg.opt_sliding_window
            c_wu = max(0.0, min(1.0, double(T.window_u)));
            c_wn = decode_window_u(c_wu, win_min_s, win_max_s);
        else
            c_wu = hist_win_u(1);
            c_wn = base_win;
        end

        % Deduplicate near-identical evaluations
        is_dup = abs(hist_scale - c_sc) < 1e-3 & abs(hist_ep - c_ep) < 0.5 & ...
                 ((isinf(hist_win) & isinf(c_wn)) | (~isinf(hist_win) & ~isinf(c_wn) & abs(hist_win - c_wn) < 1.5));
        if any(is_dup)
            idx_hit = find(is_dup, 1, 'first');
            neg_obj = -hist_obj(idx_hit);
            return;
        end

        [cand_m, state] = eval_candidate(c_sc, c_ep, c_wn, EEG_eval, ref_matrix, cfg, state, false);
        if ~isempty(cand_m.err_msg), err_msgs{end+1} = cand_m.err_msg; end
        obj_v = compute_objective(cand_m, base_m, state, cfg);

        hist_scale(end+1, 1)  = c_sc;
        hist_ep(end+1, 1)     = c_ep;
        hist_win(end+1, 1)    = c_wn;
        hist_win_u(end+1, 1)  = c_wu;
        hist_sen(end+1, 1)    = cand_m.ea_sensai_1s;
        hist_sen_sl(end+1, 1) = cand_m.ea_sensai_slow;
        hist_enova(end+1, 1)  = cand_m.enova_robust;
        hist_obj(end+1, 1)    = obj_v;
        neg_obj = -obj_v;
    end
end

%% =========================================================================
%  Configuration & Bounds
%% =========================================================================
function cfg = parse_bo_opts(opts, nbchan, pnts, srate)
    cfg = struct();
    cfg.opt_strength       = get_opt(opts, 'opt_strength', true);
    cfg.opt_epoch_size     = get_opt(opts, 'opt_epoch_size', false);
    cfg.opt_sliding_window = get_opt(opts, 'opt_sliding_window', false);

    cfg.fixed_threshold_type = get_opt(opts, 'fixed_threshold_type', 'auto');
    cfg.fixed_epoch_size     = get_opt(opts, 'fixed_epoch_size', 12);
    cfg.fixed_sliding_window = get_opt(opts, 'fixed_sliding_window', Inf);

    cfg.lowcut_frequency     = get_opt(opts, 'lowcut_frequency', 0.1);
    cfg.signal_type          = lower(char(get_opt(opts, 'signal_type', 'eeg')));
    cfg.parallelize          = logical(get_opt(opts, 'parallelize', false));
    cfg.verbose              = double(get_opt(opts, 'verbose', 1));
    cfg.plot_opt             = logical(get_opt(opts, 'plot_opt', false));
    cfg.k_channel_multiplier = double(get_opt(opts, 'k_channel_multiplier', 1.0));
    cfg.ep_min               = 6;
    cfg.ep_max               = 22;
    cfg.max_opt_sec          = 180;
    cfg.improve_margin       = get_opt(opts, 'improve_margin', 1.40);

    if isfield(opts, 'reference_mode') && ~isempty(opts.reference_mode)
        cfg.reference_mode = char(opts.reference_mode);
    elseif strcmpi(cfg.signal_type, 'meg')
        cfg.reference_mode = 'None';
    else
        cfg.reference_mode = 'AvgRef';
    end

    d_active = double(cfg.opt_strength) + double(cfg.opt_epoch_size) + double(cfg.opt_sliding_window);
    if isfield(opts, 'max_evals') && ~isempty(opts.max_evals)
        cfg.max_evals = opts.max_evals;
    else
        switch max(1, d_active)
            case 1, cfg.max_evals = 12;
            case 2, cfg.max_evals = 18;
            otherwise, cfg.max_evals = 24;
        end
    end

    % Resolve baseline anchors for non-optimized or starting points
    if cfg.opt_strength
        cfg.anchor_scale   = 7.0;
        cfg.anchor_thr_str = 'auto';
    else
        cfg.anchor_thr_str = cfg.fixed_threshold_type;
        cfg.anchor_scale   = parse_scale_anchor(cfg.fixed_threshold_type);
    end
    if cfg.opt_epoch_size || ~isnumeric(cfg.fixed_epoch_size) || isnan(cfg.fixed_epoch_size)
        cfg.anchor_epoch = 12;
    else
        cfg.anchor_epoch = max(cfg.ep_min, min(cfg.ep_max, round(double(cfg.fixed_epoch_size))));
    end
    if cfg.opt_sliding_window || ~isnumeric(cfg.fixed_sliding_window) || isnan(cfg.fixed_sliding_window)
        cfg.anchor_window = Inf;
    else
        cfg.anchor_window = double(cfg.fixed_sliding_window);
    end
    [~] = nbchan; [~] = pnts; [~] = srate;
end

function s = parse_scale_anchor(thr)
    if ischar(thr) || isstring(thr)
        ts = lower(strtrim(char(thr)));
        if strcmp(ts, 'auto-'), s = 6.0;
        elseif strcmp(ts, 'auto+'), s = 8.0;
        elseif strncmp(ts, 'auto:', 5), s = str2double(ts(6:end));
        else, s = 7.0;
        end
    else
        s = 7.0;
    end
    if isnan(s), s = 7.0; end
end

function [win_min_s, win_max_s, can_slide] = compute_window_bounds(T_sub, want_slide)
    if ~want_slide || T_sub < 20
        win_min_s = 15; win_max_s = 120; can_slide = false;
        return;
    end
    win_min_s = max(10, round(0.20 * min(T_sub, 100)));
    win_max_s = min(120, max(win_min_s + 10, round(0.55 * T_sub)));
    can_slide = (win_max_s >= win_min_s + 5);
end

function win_s = decode_window_u(u, w_min, w_max)
    % u in [0, 0.80) maps log-uniformly to [w_min, w_max]; u >= 0.80 -> Inf
    if u >= 0.80
        win_s = Inf;
    else
        frac = min(1.0, max(0.0, u / 0.799));
        win_s = round(w_min * ((w_max / w_min) ^ frac));
        win_s = max(w_min, min(w_max, win_s));
    end
end

function u = encode_window_u(win_s, w_min, w_max)
    if isinf(win_s) || w_max <= w_min
        u = 0.90;
    else
        wc = max(w_min, min(w_max, double(win_s)));
        frac = log(wc / w_min) / log(w_max / w_min);
        u = max(0.0, min(0.79, 0.79 * frac));
    end
end

function tf = eq_win(w1, w2)
    if isinf(w1) && isinf(w2)
        tf = true;
    elseif isinf(w1) || isinf(w2)
        tf = false;
    else
        tf = abs(w1 - w2) < 1.5;
    end
end

function [vars, init_tbl, anchor_rows] = build_search_space(cfg, base_scale, base_ep, win_min_s, win_max_s, base_enova)
    vars = [];
    cols = {};
    var_names = {};
    if nargin < 6 || ~isfinite(base_enova), base_enova = 0.0; end
    % Noise-agnostic safe strength bounds: prevent pathological under-cleaning
    % on intermittent/moderate contamination (>10% ENOVA), while avoiding the
    % [7.5..8.8] log-percentile discontinuity jump unless base_scale itself is high.
    if base_enova > 10.0
        sc_lo = 2.20;
    else
        sc_lo = 0.80;
    end
    sc_hi = min(9.50, max(7.45, base_scale + 0.50));
    clamp_sc = @(x) max(sc_lo, min(sc_hi, x));

    if base_enova > 10.0
        seeds_str = [2.6; 3.5; 4.4; 5.4; 6.4; 7.3; 3.0; 6.0];
    else
        seeds_str = [1.2; 2.4; 3.5; 4.6; 5.6; 6.5; 7.3; 3.0];
    end
    seeds_str = clamp_sc(seeds_str);
    seeds_ep  = [7; 16; 10; 21; 14];
    seeds_wu  = [0.24; 0.52; 0.74; 0.12; 0.85];

    if cfg.opt_strength
        v = optimizableVariable('auto_scale', [sc_lo, sc_hi], 'Type', 'real');
        vars = [vars, v]; %#ok<AGROW>
        var_names{end+1} = 'auto_scale';
        cols{end+1} = seeds_str;
    end
    if cfg.opt_epoch_size
        v = optimizableVariable('epoch_size_cycles', [cfg.ep_min, cfg.ep_max], 'Type', 'integer');
        vars = [vars, v]; %#ok<AGROW>
        var_names{end+1} = 'epoch_size_cycles';
        cols{end+1} = seeds_ep;
    end
    if cfg.opt_sliding_window
        v = optimizableVariable('window_u', [0.0, 1.0], 'Type', 'real');
        vars = [vars, v]; %#ok<AGROW>
        var_names{end+1} = 'window_u';
        cols{end+1} = seeds_wu;
    end

    d = numel(vars);
    b_sc = clamp_sc(base_scale);
    b_ep = max(cfg.ep_min, min(cfg.ep_max, round(base_ep)));
    b_wu = encode_window_u(cfg.anchor_window, win_min_s, win_max_s);

    if d == 1
        anchor_rows = cols{1}(:);
    elseif d == 2
        % Axis-anchored 1D probes + space-filling joint pairs (9 seeds)
        if cfg.opt_strength && cfg.opt_sliding_window
            anchor_rows = [ ...
                b_sc,           0.25; ...
                b_sc,           0.55; ...
                b_sc,           0.68; ...
                b_sc,           0.75; ...
                clamp_sc(2.6),  b_wu; ...
                clamp_sc(4.4),  b_wu; ...
                clamp_sc(7.35), b_wu; ...
                clamp_sc(4.6),  0.50; ...
                clamp_sc(7.10), 0.28  ...
            ];
        elseif cfg.opt_strength && cfg.opt_epoch_size
            anchor_rows = [ ...
                b_sc,            7;   ...
                b_sc,           16;   ...
                b_sc,           21;   ...
                clamp_sc(2.6),  b_ep; ...
                clamp_sc(4.4),  b_ep; ...
                clamp_sc(7.35), b_ep; ...
                clamp_sc(3.8),  18;   ...
                clamp_sc(5.8),   8;   ...
                clamp_sc(7.20),  7    ...
            ];
        else % opt_epoch_size && opt_sliding_window
            anchor_rows = [ ...
                b_ep, 0.25; ...
                b_ep, 0.55; ...
                b_ep, 0.75; ...
                 7,   b_wu; ...
                16,   b_wu; ...
                21,   b_wu; ...
                 8,   0.30; ...
                15,   0.65; ...
                20,   0.48  ...
            ];
        end
    else
        % 3D nested axis-anchored + Latin joint probes (13 seeds)
        anchor_rows = [ ...
            b_sc,           b_ep, 0.25; ...
            b_sc,           b_ep, 0.55; ...
            b_sc,           b_ep, 0.68; ...
            b_sc,            7,   b_wu; ...
            b_sc,           20,   b_wu; ...
            clamp_sc(2.6),  b_ep, b_wu; ...
            clamp_sc(4.4),  b_ep, b_wu; ...
            clamp_sc(7.35), b_ep, b_wu; ...
            clamp_sc(4.6),  16,   0.66; ...
            clamp_sc(4.2),  12,   0.72; ...
            clamp_sc(5.4),   7,   0.30; ...
            clamp_sc(6.4),  16,   0.65; ...
            clamp_sc(7.25),  9,   0.28  ...
        ];
    end
    init_tbl = array2table(anchor_rows, 'VariableNames', var_names);
end

%% =========================================================================
%  Interior Stratified Subsampling
%% =========================================================================
function [data_sub, bl_info] = build_stratified_subsample(data, srate, max_opt_sec)
    [~, pnts] = size(data);
    rec_sec = pnts / srate;
    if rec_sec <= max_opt_sec * 1.15
        data_sub = data;
        bl_info = struct('n_blocks', 1);
        return;
    end

    % Sample 6 evenly spaced 30-s interior blocks across [12% .. 88%] of recording
    n_blocks = 6;
    block_len = max(round(5 * srate), floor((max_opt_sec * srate) / n_blocks));
    fade_len = min(round(0.25 * srate), floor(block_len / 8));
    centers_frac = linspace(0.12, 0.88, n_blocks);

    blocks = cell(1, n_blocks);
    for b = 1:n_blocks
        c_idx = round(centers_frac(b) * pnts);
        s1 = max(1, min(pnts - block_len + 1, c_idx - floor(block_len / 2)));
        s2 = min(pnts, s1 + block_len - 1);
        blocks{b} = data(:, s1:s2);
    end
    data_sub = stitch_blocks_cosine_multi(blocks, fade_len);
    bl_info = struct('n_blocks', n_blocks);
end

function out = stitch_blocks_cosine_multi(blocks, fade_len)
    out = blocks{1};
    for k = 2:numel(blocks)
        nxt = blocks{k};
        if fade_len < 2 || size(out, 2) < 2 * fade_len || size(nxt, 2) < 2 * fade_len
            out = [out, nxt]; %#ok<AGROW>
        else
            w = 0.5 * (1 - cos(pi * (0:(fade_len - 1)) / (fade_len - 1)));
            seam = bsxfun(@times, out(:, end-fade_len+1:end), 1 - w) + ...
                   bsxfun(@times, nxt(:, 1:fade_len), w);
            out = [out(:, 1:end-fade_len), seam, nxt(:, fade_len+1:end)]; %#ok<AGROW>
        end
    end
end

%% =========================================================================
%  Candidate Evaluation & Multi-Scale Noise-Agnostic Metrics
%% =========================================================================
function [m, state] = eval_candidate(sc_val, ep_cyc, win_sec, EEG_in, ref_matrix, cfg, state, is_baseline)
    m = struct('sensai_1s', -100, 'sensai_slow', -100, 'ea_sensai_1s', -100, 'ea_sensai_slow', -100, ...
               'ssi_1s', 0, 'nsi_1s', 100, 'ea_nsi_1s', 100, ...
               'ssi_slow', 0, 'nsi_slow', 100, 'enova_mean', 100, 'enova_med', 100, ...
               'enova_robust', 100, 'enova_clean_q', 100, 'enova_ceiling', 100, ...
               'enova_top25', 100, 'enova_eff', 100, 'ssi_top25', 0, ...
               'ssi_dirty_gain', 0, 'ssi_clean_drop', 0, 'ssi_dirty_mean', 0, 'ssi_clean_mean', 0, ...
               'tot_var', 0, 'clean_ep_var', 0, 'pr_cl', 1.0, 'psd_log', [], 'psd_corr_vs_base', 1.0, ...
               'err_msg', '');
    try
        if cfg.opt_strength
            if is_baseline || (isfield(state, 'base_scale_resolved') && abs(sc_val - state.base_scale_resolved) <= 0.15)
                thr_arg = cfg.anchor_thr_str;
            else
                thr_arg = sprintf('auto:%.6f', sc_val);
            end
        else
            thr_arg = cfg.fixed_threshold_type;
        end
        inner_opts = struct('silent', true, 'k_channel_multiplier', cfg.k_channel_multiplier);
        [~, EEG_clean, EEG_art] = evalc( ...
            'GEDAI(EEG_in, thr_arg, ep_cyc, cfg.lowcut_frequency, ref_matrix, cfg.parallelize, false, inf, inf, cfg.signal_type, win_sec, cfg.reference_mode, inner_opts);');

        X_cl = double(EEG_clean.data);
        X_ar = double(EEG_art.data);
        X_in_hp = X_cl + X_ar;
        refCOV_used = EEG_clean.etc.GEDAI.refCOV;

        if is_baseline || isempty(state.outer_noise_mult)
            if strcmpi(cfg.signal_type, 'meg')
                state.outer_noise_mult = 3.0;
                state.w_dirty = 0.0; state.w_rank = 0.0; state.w_hi_meff = 0.0;
                state.base_scale_resolved = sc_val;
            else
                [raw_z3, w_rank_z3, w_macro_z3, dip_frac_z3] = compute_outer_z3_noise_multiplier(X_in_hp, EEG_in.srate, refCOV_used);
                if isfield(EEG_clean.etc.GEDAI, 'w_rank') && isfield(EEG_clean.etc.GEDAI, 'w_macro')
                    w_rank_z3  = EEG_clean.etc.GEDAI.w_rank;
                    w_macro_z3 = EEG_clean.etc.GEDAI.w_macro;
                end
                if isfield(EEG_clean.etc.GEDAI, 'dip_frac')
                    dip_frac_z3 = EEG_clean.etc.GEDAI.dip_frac;
                end
                meff_rec = raw_z3;
                if isfield(EEG_clean.etc.GEDAI, 'm_eff_eeg')
                    meff_rec = EEG_clean.etc.GEDAI.m_eff_eeg;
                end
                [~, ~, ~, ~, en_0] = SENSAI_basic(X_cl, X_ar, EEG_in.srate, 1.0, refCOV_used, 1.0, cfg.signal_type);
                en_0 = min(1.0, max(0.0, en_0));
                en_med0 = 100 * median(en_0);
                M_d_rec = double(min(3, EEG_in.nbchan));
                r_sub_rec = (M_d_rec^3) / max(double(EEG_in.nbchan - 1), 1.0);
                w_ch_dof  = 1.0 ./ (1.0 + exp(-(r_sub_rec - 0.85) / 0.08));
                w_ch_dof_g = 1.0 ./ (1.0 + exp(-(r_sub_rec - 1.25) / 0.08));
                w_hi_meff = (1.0 - w_ch_dof) * max(0.0, min(1.0, (meff_rec - (M_d_rec - 0.5)) / max(0.4 * M_d_rec, 1e-12)));
                w_dip_eog = 1.0 ./ (1.0 + exp(-(dip_frac_z3 - 0.65) / 0.030));
                w_z3_low  = 1.0 ./ (1.0 + exp((raw_z3 - 3.35) / 0.25));
                w_en_50   = 1.0 ./ (1.0 + exp(-(en_med0 - 40.0) / 5.0));
                w_en_20   = 1.0 ./ (1.0 + exp(-(en_med0 - 15.0) / 2.5));
                w_dirty   = (1.0 - w_rank_z3) * max(w_macro_z3 * w_en_20, w_dip_eog * max(w_z3_low, w_ch_dof) * (1.0 - w_ch_dof_g) * w_en_50);
                state.w_dirty   = w_dirty;
                state.w_rank    = w_rank_z3;
                state.w_hi_meff = w_hi_meff;
                % Keep meaningful NSI penalty floor (>= 1.65) so heavy-artifact regimes never drop cortical protection
                state.outer_noise_mult = max(1.65, min(3.20, (0.95 - 0.25 * max(w_dirty, w_rank_z3)) * raw_z3));
                state.base_scale_resolved = max(0.10, min(10.00, GEDAI_sc_to_strength(0.50 * (2.0 ^ (w_rank_z3 - w_macro_z3)))));
            end
            % Input baseline alignments (once)
            [~, ssi_in_1s, ~, ~, ssi_in_dist, ~] = compute_outer_subspace_metrics(X_in_hp, zeros(size(X_in_hp)), EEG_in.srate, 1.0, refCOV_used, 1.0, cfg.signal_type);
            state.ssi_in_1s_mean = ssi_in_1s;
            state.ssi_in_1s = ssi_in_dist;
        end

        % 1. Energy-aware 1-s Broadband Subspace & Epoch ENOVA metrics
        [ea_sen1, ssi1, nsi1_raw, ea_nsi1, ssi_out_dist, en_ep] = compute_outer_subspace_metrics( ...
            X_cl, X_ar, EEG_in.srate, 1.0, refCOV_used, state.outer_noise_mult, cfg.signal_type);
        sen1 = ssi1 - state.outer_noise_mult * nsi1_raw;
        en_clip = min(1.0, max(0.0, en_ep));
        en_mean = 100 * mean(en_clip);
        en_med  = 100 * median(en_clip);
        en_rob  = 0.5 * en_mean + 0.5 * en_med;

        if is_baseline || ~isfield(state, 'base_top25_idx') || isempty(state.base_top25_idx) || max(state.base_top25_idx) > numel(en_clip)
            [~, en_ord] = sort(en_clip, 'descend');
            n_top25 = max(1, round(0.25 * numel(en_clip)));
            state.base_top25_idx = en_ord(1:n_top25);
            if numel(state.ssi_in_1s) == numel(en_clip)
                state.ssi_in_top25 = 100 * mean(state.ssi_in_1s(state.base_top25_idx));
            else
                state.ssi_in_top25 = state.ssi_in_1s_mean;
            end
        end
        en_top25 = 100 * mean(en_clip(state.base_top25_idx));
        en_eff   = max(en_rob, 0.50 * en_top25);
        if numel(ssi_out_dist) == numel(en_clip)
            ssi_top25 = 100 * mean(ssi_out_dist(state.base_top25_idx));
        else
            ssi_top25 = ssi1;
        end

        % Clean vs. dirty input epoch stratification
        ep_pts_1s = max(2, round(EEG_in.srate * 1.0));
        n_ep_1s = floor(size(X_cl, 2) / ep_pts_1s);
        if numel(state.ssi_in_1s) == numel(ssi_out_dist) && numel(en_clip) == numel(ssi_out_dist) && n_ep_1s == numel(en_clip)
            in_med = median(state.ssi_in_1s);
            dirty_ep = state.ssi_in_1s <= in_med;
            clean_ep = state.ssi_in_1s >  in_med;
            if ~any(clean_ep), clean_ep = true(size(state.ssi_in_1s)); end
            if any(dirty_ep)
                ssi_dirty_gain = 100 * mean(ssi_out_dist(dirty_ep) - state.ssi_in_1s(dirty_ep));
                ssi_dirty_mean = 100 * mean(ssi_out_dist(dirty_ep));
            else
                ssi_dirty_gain = 0;
                ssi_dirty_mean = 100 * mean(ssi_out_dist);
            end
            ssi_clean_drop = 100 * mean(max(0, state.ssi_in_1s(clean_ep) - ssi_out_dist(clean_ep)));
            ssi_clean_mean = 100 * mean(ssi_out_dist(clean_ep));
            en_clean_q = 100 * median(en_clip(clean_ep));
            ep_var_vec = reshape(mean(var(reshape(X_cl(:, 1:(n_ep_1s * ep_pts_1s)), size(X_cl, 1), ep_pts_1s, n_ep_1s), 0, 2), 1), 1, n_ep_1s);
            clean_ep_var = mean(ep_var_vec(clean_ep));
        else
            ssi_dirty_gain = 0; ssi_clean_drop = 0; en_clean_q = en_med;
            ssi_dirty_mean = ssi1; ssi_clean_mean = ssi1;
            clean_ep_var = mean(var(X_cl, 0, 2));
        end

        % 2. Energy-aware Slow-band (0.5 - 4 Hz, 4-s epoch) SENSAI for slow-wave protection
        [ea_sen_sl, sen_sl, ssi_sl, nsi_sl] = eval_slowband_sensai(X_cl, X_ar, EEG_in.srate, refCOV_used, 0.75 * state.outer_noise_mult, cfg.signal_type);

        % 3. Scale-invariant Surviving Variance, Spatial PR, & Log-PSD shape
        [tot_var, pr_cl, psd_log] = compute_spectral_pr_stats(X_cl, EEG_in.srate);
        if ~is_baseline && isfield(state, 'base_psd_log') && ~isempty(state.base_psd_log) && numel(psd_log) == numel(state.base_psd_log) && numel(psd_log) >= 5
            cc_p = corrcoef(psd_log, state.base_psd_log);
            psd_corr = cc_p(1, 2);
            if ~isfinite(psd_corr), psd_corr = 1.0; end
        else
            psd_corr = 1.0;
        end
        if is_baseline
            state.base_psd_log = psd_log;
        end

        if ~isfinite(sen1), sen1 = -100; end
        if ~isfinite(ea_sen1), ea_sen1 = -100; end
        if ~isfinite(sen_sl), sen_sl = sen1; end
        if ~isfinite(ea_sen_sl), ea_sen_sl = ea_sen1; end

        m.sensai_1s      = sen1;
        m.sensai_slow    = sen_sl;
        m.ea_sensai_1s   = ea_sen1;
        m.ea_sensai_slow = ea_sen_sl;
        m.ssi_1s         = ssi1;
        m.nsi_1s         = nsi1_raw;
        m.ea_nsi_1s      = ea_nsi1;
        m.ssi_slow       = ssi_sl;
        m.nsi_slow       = nsi_sl;
        m.enova_mean     = en_mean;
        m.enova_med      = en_med;
        m.enova_robust   = en_rob;
        m.enova_clean_q  = en_clean_q;
        m.enova_ceiling  = min(92.0, en_rob + 12.0 + 4.0 * state.w_dirty);
        m.enova_top25    = en_top25;
        m.enova_eff      = en_eff;
        m.ssi_top25      = ssi_top25;
        m.ssi_dirty_gain = ssi_dirty_gain;
        m.ssi_clean_drop = ssi_clean_drop;
        m.ssi_dirty_mean = ssi_dirty_mean;
        m.ssi_clean_mean = ssi_clean_mean;
        m.tot_var        = tot_var;
        m.clean_ep_var   = clean_ep_var;
        m.pr_cl          = pr_cl;
        m.psd_log        = psd_log;
        m.psd_corr_vs_base = psd_corr;
    catch ME
        m.err_msg = ME.message;
    end
end

function obj_v = compute_objective(cand_m, base_m, state, cfg)
    if ~isempty(cand_m.err_msg) || ~isfinite(cand_m.ea_sensai_1s)
        obj_v = -200.0;
        return;
    end

    % Energy-aware multi-scale SENSAI blend: 55% broadband (1s) + 45% slow-delta (4s, 0.5-4.5 Hz)
    multi_sensai = 0.55 * cand_m.ea_sensai_1s + 0.45 * cand_m.ea_sensai_slow;

    % Marginal dirty recovery & clean-epoch SSI protection relative to baseline anchor
    dirty_bonus         = 0.15 * max(-10.0, min(10.0, cand_m.ssi_dirty_mean - base_m.ssi_dirty_mean));
    clean_ssi_drop_base = max(0.0, base_m.ssi_clean_mean - cand_m.ssi_clean_mean);
    clean_ssi_drop_in   = max(0.0, cand_m.ssi_clean_drop - base_m.ssi_clean_drop);
    clean_guard         = dirty_bonus - 0.90 * clean_ssi_drop_base - 0.55 * clean_ssi_drop_in;

    % Relative surviving variance, clean-half variance, spectral shape, & spatial rank guards
    tiny = realmin('double');
    var_surv       = cand_m.tot_var / max(base_m.tot_var, tiny);
    clean_var_surv = cand_m.clean_ep_var / max(base_m.clean_ep_var, tiny);
    pr_ratio       = cand_m.pr_cl / max(base_m.pr_cl, 1.0);

    % Allow deeper global variance reduction ONLY when baseline SSI has room, both broadband SSI
    % and slow-band EA_SENSAI jump strongly, and spectral/rank shapes stay intact.
    ssi_room    = 1.0 - max(0.0, min(1.0, (base_m.ssi_1s - 65.0) / 20.0));
    ssi_gain_f  = max(0.0, min(1.0, (cand_m.ssi_1s - base_m.ssi_1s - 1.5) / 8.0));
    slow_gain_f = max(0.0, min(1.0, (cand_m.ea_sensai_slow - base_m.ea_sensai_slow - 2.0) / 8.0));
    dist_ok     = max(0.0, min(1.0, (cand_m.psd_corr_vs_base - 0.980) / 0.015)) * ...
                  max(0.0, min(1.0, (1.16 - pr_ratio) / 0.12));
    allow_drop  = 0.04 + 0.45 * ssi_room * ssi_gain_f * slow_gain_f * dist_ok;

    loss_glob  = max(0.0, (1.0 - allow_drop) - var_surv);
    loss_clean = max(0.0, 0.975 - clean_var_surv);
    surv_pen   = min(50.0, 55.0 * (loss_glob / 0.16)^1.4 + 48.0 * (loss_clean / 0.085)^1.4);

    % Spectral/PR distortion penalties activate strictly when removing more variance than baseline
    aggr_gate = max(0.0, min(1.0, max( ...
        (0.98 - min(var_surv, clean_var_surv)) / 0.08, ...
        (cand_m.enova_robust - base_m.enova_robust - 1.5) / 7.0)));
    psd_pen   = aggr_gate * min(35.0, 260.0 * max(0.0, 0.994 - cand_m.psd_corr_vs_base));
    pr_pen    = aggr_gate * min(30.0, 45.0 * max(0.0, pr_ratio - 1.10));

    % Remaining-variance-adaptive ENOVA over-cleaning ceiling
    en_margin_rob = min(0.18 * base_m.enova_robust + 1.2, 0.14 * (100.0 - base_m.enova_robust) + 1.2);
    en_margin_cln = min(0.16 * base_m.enova_clean_q + 1.0, 0.14 * (100.0 - base_m.enova_clean_q) + 1.0);
    ex_rob = max(0.0, cand_m.enova_robust - (base_m.enova_robust + en_margin_rob));
    ex_cln = max(0.0, cand_m.enova_clean_q - (base_m.enova_clean_q + en_margin_cln));
    en_mult = 1.0;
    if base_m.enova_robust > 55.0 && base_m.ssi_1s > 80.0
        en_mult = 1.5;
    end
    en_pen = min(40.0, en_mult * (1.4 * (ex_rob / 3.0)^1.4 + 1.2 * (ex_cln / 2.5)^1.4) + ...
                 (en_mult - 1.0) * 1.6 * aggr_gate);

    % Under-cleaning guard: when baseline already detected substantial artifact (>10% or >15% ENOVA),
    % penalize sharp drops in artifact variance removal that leave EOG/EMG/noise behind.
    if base_m.enova_robust > 15.0
        under_ex  = max(0.0, 0.72 * base_m.enova_robust - cand_m.enova_robust);
        under_pen = min(45.0, 25.0 * (under_ex / max(0.20 * base_m.enova_robust, 3.5))^1.5);
    elseif base_m.enova_robust > 10.0
        under_ex  = max(0.0, 0.68 * base_m.enova_robust - cand_m.enova_robust);
        under_pen = min(40.0, 18.0 * (under_ex / max(0.25 * base_m.enova_robust, 4.0))^1.5);
    else
        under_pen = 0.0;
    end

    % Top-quartile intermittent burst guards: protect minority artifact bursts (e.g. 25% EOG/EMG)
    % without restricting truly clean recordings (where baseline top-25% ENOVA stays <= 22%).
    if base_m.enova_top25 > 22.0
        under_top_ex  = max(0.0, 0.72 * base_m.enova_top25 - cand_m.enova_top25);
        under_top_pen = min(45.0, 26.0 * (under_top_ex / max(0.20 * base_m.enova_top25, 4.0))^1.5);
    else
        under_top_pen = 0.0;
    end

    burst_gain_base = max(0.0, base_m.ssi_top25 - state.ssi_in_top25);
    if base_m.enova_top25 > 22.0 && burst_gain_base > 4.0
        burst_ssi_drop = max(0.0, base_m.ssi_top25 - cand_m.ssi_top25);
        burst_ssi_pen  = min(45.0, 1.35 * burst_ssi_drop);
    else
        burst_ssi_pen  = 0.0;
    end

    obj_v = multi_sensai + clean_guard - surv_pen - psd_pen - pr_pen - en_pen - under_pen - under_top_pen - burst_ssi_pen;
    [~] = cfg;
end

function [ea_sen_sl, sen_sl, ssi_sl, nsi_sl] = eval_slowband_sensai(X_cl, X_ar, srate, refCOV_used, noise_mult_sl, signal_type)
    pnts = size(X_cl, 2);
    ep_sec = 4.0;
    if pnts < round(ep_sec * srate * 2)
        [ea_sen_sl, ssi_sl, nsi_sl] = compute_outer_subspace_metrics(X_cl, X_ar, srate, 1.0, refCOV_used, noise_mult_sl, signal_type);
        sen_sl = ssi_sl - noise_mult_sl * nsi_sl;
        return;
    end
    k_lo = max(1, round(srate / 4.5));
    k_hi = max(k_lo + 1, round(srate / 0.5));
    X_cl_s = movmean(X_cl, k_lo, 2) - movmean(X_cl, k_hi, 2);
    X_ar_s = movmean(X_ar, k_lo, 2) - movmean(X_ar, k_hi, 2);
    [ea_sen_sl, ssi_sl, nsi_sl] = compute_outer_subspace_metrics(X_cl_s, X_ar_s, srate, ep_sec, refCOV_used, noise_mult_sl, signal_type);
    sen_sl = ssi_sl - noise_mult_sl * nsi_sl;
end

function [ea_sensai, ssi_mean, nsi_raw_mean, ea_nsi_mean, ssi_ep_vec, en_ep_vec] = compute_outer_subspace_metrics(X_cl, X_ar, srate, ep_s, refCOV_used, noise_mult, signal_type)
    refC = real(double(refCOV_used));
    if ndims(refC) == 3, refC = mean(refC, 3); end
    refC = (refC + refC') / 2;
    tr = trace(refC); if isfinite(tr) && tr > 0, refC = refC / tr; end
    n_ch = size(refC, 1);
    refC_reg = 0.95 * refC + 0.05 * (trace(refC) / n_ch) * eye(n_ch);
    refC_reg = (refC_reg + refC_reg') / 2;

    if strcmpi(signal_type, 'meg')
        cov_p = cov(double(X_cl + X_ar)');
        cov_p = (cov_p + cov_p') / 2;
        [~, Dp] = eig(cov_p, refC_reg);
        ep_sort = sort(real(diag(Dp)), 'descend');
        mp = median(ep_sort);
        if mp > 0, ne = ep_sort / mp; else, ne = ep_sort; end
        if numel(ne) >= 3 && (ne(3) > 200 || (ne(1) > 0 && ne(2) / ne(1) > 0.20 && ne(1) < 12000))
            M = min(3, n_ch);
        else
            M = min(2, n_ch);
        end
    else
        M = min(3, n_ch);
    end

    [Vref, Dref] = eig(refC_reg);
    [~, idxRef] = sort(real(diag(Dref)), 'descend');
    M = min(M, size(Vref, 2));
    Bref = Vref(:, idxRef(1:M));

    ep_pts = max(2, round(srate * ep_s));
    n_ep = floor(size(X_cl, 2) / ep_pts);
    if n_ep < 1
        ea_sensai = 0; ssi_mean = 0; nsi_raw_mean = 0; ea_nsi_mean = 0;
        ssi_ep_vec = 0; en_ep_vec = 0;
        return;
    end
    X_ep = reshape(X_cl(:, 1:(n_ep * ep_pts)), n_ch, ep_pts, n_ep);
    A_ep = reshape(X_ar(:, 1:(n_ep * ep_pts)), n_ch, ep_pts, n_ep);
    ssi_ep_vec = zeros(1, n_ep);
    nsi_ep_vec = zeros(1, n_ep);
    en_ep_vec  = zeros(1, n_ep);
    global_var = var(double(X_cl(:) + X_ar(:)));
    ep_v_floor = max(1e-12 * global_var, realmin('double'));

    for e = 1:n_ep
        Cs = cov(X_ep(:, :, e)'); Cs = (Cs + Cs') / 2;
        if trace(Cs) > 0
            [Vs, Ds] = eig(Cs); [evs, os] = sort(real(diag(Ds)), 'descend');
            if sum(evs > 1e-12 * max(evs(1), 0)) >= M
                ssi_ep_vec(e) = prod(subspace_angles(Vs(:, os(1:M)), Bref));
            end
        end
        Ca = cov(A_ep(:, :, e)'); Ca = (Ca + Ca') / 2;
        if trace(Ca) > 0
            [Va, Da] = eig(Ca); [eva, oa] = sort(real(diag(Da)), 'descend');
            k_n = sum(eva > 1e-12 * max(eva(1), 0));
            if strcmpi(signal_type, 'meg') && k_n > 0
                s_n = svd(Va(:, oa(1:min(M, k_n)))' * Bref);
                nsi_ep_vec(e) = sum(s_n .^ 6);
            elseif k_n >= M
                nsi_ep_vec(e) = prod(subspace_angles(Va(:, oa(1:M)), Bref));
            end
        end
        vo = var(reshape(X_ep(:, :, e) + A_ep(:, :, e), [], 1));
        vn = var(reshape(A_ep(:, :, e), [], 1));
        if vo > ep_v_floor
            en_ep_vec(e) = min(1.0, max(0.0, vn / vo));
        end
    end
    w_act = en_ep_vec ./ (en_ep_vec + 0.002);
    ssi_mean     = 100 * mean(ssi_ep_vec);
    nsi_raw_mean = 100 * mean(nsi_ep_vec);
    ea_nsi_mean  = 100 * mean(nsi_ep_vec .* w_act);
    ea_sensai    = ssi_mean - noise_mult * ea_nsi_mean;
end

function [tot_var, pr_cl, psd_log] = compute_spectral_pr_stats(X_cl, srate)
    tiny = realmin('double');
    tot_var = sum(var(X_cl, 0, 2));
    C = cov(X_cl');
    C = (C + C') / 2;
    ev = max(real(eig(C)), 0);
    pr_cl = (sum(ev)^2) / max(sum(ev.^2), tiny);

    % Fast 2-s Hann periodogram across channels in [0.5 .. 45] Hz
    nfft = max(16, round(2.0 * srate));
    n_seg = floor(size(X_cl, 2) / nfft);
    if n_seg < 1
        psd_log = [];
        return;
    end
    n_use = min(n_seg, 90);
    seg_idx = round(linspace(1, n_seg, n_use));
    w = 0.5 * (1 - cos(2 * pi * (0:(nfft - 1)) / max(1, nfft - 1)));
    w = w / norm(w);
    n_ch = size(X_cl, 1);
    X_blk = reshape(X_cl(:, 1:(n_seg * nfft)), n_ch, nfft, n_seg);
    X_blk = X_blk(:, :, seg_idx);
    X_w = bsxfun(@times, X_blk, w);
    F = fft(X_w, nfft, 2);
    P = abs(F(:, 1:(floor(nfft/2) + 1), :)) .^ 2;
    pow_spec = squeeze(mean(mean(P, 3), 1));
    freqs = (0:floor(nfft/2)) * (srate / nfft);
    fmask = freqs >= 0.5 & freqs <= min(45.0, 0.45 * srate);
    if sum(fmask) >= 5
        psd_log = log10(pow_spec(fmask)' + 1e-12 * max(pow_spec(fmask)) + tiny);
    else
        psd_log = [];
    end
end

function [m_eff, w_rank, w_macro, dip_frac] = compute_outer_z3_noise_multiplier(eeg_data, srate, refCOV)
    w_rank   = 0.0;
    w_macro  = 0.0;
    dip_frac = 0.5;
    if ndims(refCOV) == 3
        refCOV = mean(refCOV, 3);
    end
    refCOV = double(real(refCOV));
    refCOV = (refCOV + refCOV') / 2;
    ref_tr = trace(refCOV);
    if isfinite(ref_tr) && ref_tr > 0
        refCOV = refCOV / ref_tr;
    end

    amp_scale = sqrt(sum(var(double(eeg_data), 0, 2)));
    if ~isfinite(amp_scale) || amp_scale <= 0
        m_eff = 3.0;
        return;
    end
    eeg_data = double(eeg_data) / amp_scale;

    tiny = realmin('double');
    N_chans = size(eeg_data, 1);
    regularization_lambda = 0.05;
    reg_val = trace(refCOV) / N_chans;
    refCOV_reg = (1 - regularization_lambda) * refCOV + regularization_lambda * reg_val * eye(N_chans);
    refCOV_reg = (refCOV_reg + refCOV_reg') / 2;

    SSI_top_PCs = min(3, N_chans);
    [Vs, Ds] = eig(refCOV_reg);
    [~, sidx] = sort(diag(Ds), 'descend');
    evecs_Template_cov = Vs(:, sidx(1:SSI_top_PCs));
    evecs_lead         = Vs(:, sidx(1:min(SSI_top_PCs^2, max(1, N_chans - 1))));

    C_glob = cov(eeg_data');
    C_glob = (C_glob + C_glob') / 2;
    [Vg, Dg] = eig(C_glob);
    [ev_g, ord_g] = sort(abs(diag(Dg)), 'descend');
    Vg = Vg(:, ord_g);
    idx_mid      = max(2, round(0.20 * N_chans)):max(3, round(0.35 * N_chans));
    idx_tail80   = max(2, round(0.80 * N_chans)):max(2, N_chans - 1);
    idx_tail85   = max(2, round(0.85 * N_chans)):max(2, N_chans - 1);
    log_tail     = log10(max(median(ev_g(idx_tail80)) / max(median(ev_g(1:SSI_top_PCs)), tiny), tiny));
    log_mid_tail = log10(max(median(ev_g(idx_tail85)) / max(median(ev_g(idx_mid)), tiny), tiny));
    head_mid     = log10(max(median(ev_g(1:min(2, N_chans))) / max(median(ev_g(idx_mid)), tiny), tiny));
    dip_frac     = trace(evecs_lead' * C_glob * evecs_lead) / max(trace(C_glob), tiny);
    idx_vmid     = min(N_chans, 3):max(min(N_chans, 3), min(N_chans - 1, round(0.40 * N_chans)));
    V_mid        = Vg(:, idx_vmid);
    C_mid        = V_mid * diag(ev_g(idx_vmid)) * V_mid';
    dip_mid      = trace(evecs_lead' * C_mid * evecs_lead) / max(trace(C_mid), tiny);
    dip_eff      = 0.5 * (dip_frac + dip_mid);

    epoch_samples = max(2, round(srate * 1.0));
    n_epochs = floor(size(eeg_data, 2) / epoch_samples);
    if n_epochs < 1
        m_eff = 3.0;
        return;
    end
    X_ep = reshape(eeg_data(:, 1:(n_epochs * epoch_samples)), N_chans, epoch_samples, n_epochs);
    Eval_sub = zeros(N_chans, N_chans, n_epochs);
    Evec_sub = zeros(N_chans, N_chans, n_epochs);
    for epo = 1:n_epochs
        C_ep = cov(X_ep(:, :, epo)');
        C_ep = (C_ep + C_ep') / 2;
        c_tr = trace(C_ep) / N_chans;
        if c_tr > 0
            C_ep = (1 - 1e-9) * C_ep + (1e-9 * c_tr) * refCOV_reg;
        end
        [Evec_sub(:, :, epo), Eval_sub(:, :, epo)] = eig(C_ep, refCOV_reg, 'chol');
    end
    [m_eff, ~, ~, pk_burst] = GEDAI_compute_z3_noise_multiplier(Eval_sub, Evec_sub, refCOV_reg, evecs_Template_cov, SSI_top_PCs, -4, epoch_samples);

    eeg_slow = movmean(eeg_data, max(1, round(srate / 12)), 2) - movmean(eeg_data, max(1, round(srate / 2)), 2);
    X_ep_s   = reshape(eeg_slow(:, 1:(n_epochs * epoch_samples)), N_chans, epoch_samples, n_epochs);
    pr_s = zeros(1, n_epochs);
    pk_s = zeros(1, n_epochs);
    for epo = 1:n_epochs
        C_s = cov(X_ep_s(:, :, epo)');
        C_s = (C_s + C_s') / 2;
        c_tr = trace(C_s) / N_chans;
        if c_tr > 0
            C_s = (1 - 1e-9) * C_s + (1e-9 * c_tr) * refCOV_reg;
        end
        [~, Ev_s] = eig(C_s, refCOV_reg, 'chol');
        ev_r = abs(double(diag(Ev_s)));
        ev_s = sort(ev_r, 'ascend');
        pk_s(epo) = ev_s(end);
        ev_a = ev_s(2:end);
        pr_s(epo) = (sum(ev_a)^2) / max(sum(ev_a.^2), tiny);
    end
    tmask_s = (pk_s >= median(pk_s));
    if ~any(tmask_s), tmask_s = true(1, n_epochs); end
    PR_slow = mean(pr_s(tmask_s));
    log_burst = log10(max(pk_burst, 1.0));

    w_dip_mid  = 1.0 ./ (1.0 + exp(-(max(dip_mid, dip_eff) - 0.72) / 0.020));
    w_head     = 1.0 ./ (1.0 + exp(-(head_mid - 2.15) / 0.10));
    w_pr_slow  = 1.0 ./ (1.0 + exp((PR_slow - 2.25) / 0.18));
    w_burst    = 1.0 ./ (1.0 + exp(-(log_burst - 1.25) / 0.15));
    w_macro    = (1.0 - w_dip_mid) * w_head * w_pr_slow * w_burst;

    w_tail     = 1.0 ./ (1.0 + exp((log_tail + 3.85) / 0.10));
    w_mid_tail = 1.0 ./ (1.0 + exp((log_mid_tail + 1.85) / 0.08));
    w_dip      = 1.0 ./ (1.0 + exp(-(dip_eff - 0.55) / 0.020));
    w_rank     = w_tail * w_mid_tail * w_dip * (1.0 - w_macro);
end

function plot_bo_diagnostics(opt_results, cfg, base_m, active_names)
    figure('Color', 'w', 'Name', sprintf('GEDAI Joint BayesOpt (%s)', strjoin(active_names, '+')));
    vals = opt_results.EvaluatedObjective;
    plot(1:numel(vals), vals, '-o', 'LineWidth', 1.8, 'MarkerSize', 6);
    hold on;
    yline(opt_results.BaselineObjective, '--k', sprintf('Baseline Anchor (%.2f)', opt_results.BaselineObjective), 'LineWidth', 1.2);
    [~, b_idx] = max(vals);
    plot(b_idx, vals(b_idx), 'rp', 'MarkerSize', 12, 'MarkerFaceColor', 'r');
    xlabel('Evaluation #');
    ylabel('Multi-Scale Noise-Agnostic Objective');
    title(sprintf('Best = %.2f (Selected: %s)', opt_results.BestObjective, strjoin(active_names, ', ')));
    grid on;
    [~] = cfg; [~] = base_m;
end

function v = get_opt(s, name, default_val)
    if isstruct(s) && isfield(s, name) && ~isempty(s.(name))
        v = s.(name);
    else
        v = default_val;
    end
end
