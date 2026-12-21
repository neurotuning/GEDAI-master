function [optimalThreshold, maxSENSAIScore] = SENSAI_fminbnd(minThreshold, maxThreshold, refCOV, Eval, Evec, noise_multiplier, COV, evecs_Template_cov, signal_type, SSI_top_PCs) %#ok<INUSD>
% SENSAI_FMINBND - Optimizes the GEDAI artifact threshold via Brent's method.
%
% Accepts either (C x C x N) diagonal Eval arrays or compact (C x 1 x N)
% eigenvalue vectors, and caches per-(epoch, num_bad) subspace scores across
% Brent iterations while preserving exact v1.9 SENSAI math (active_mask,
% valid_mags floor, rank-1 dipolar rhythm guardrail, and 1e-10 quantization).

    max_number_of_epochs = 500;
    num_chans = size(refCOV, 1);
    num_epochs = size(Eval, 3);

    if num_epochs > max_number_of_epochs
        stream = RandStream('twister', 'Seed', 2);
        random_epochs = randperm(stream, num_epochs, max_number_of_epochs);
        Eval = Eval(:, :, random_epochs);
        Evec = Evec(:, :, random_epochs);
        num_epochs = max_number_of_epochs;
    end

    if size(Eval, 1) == num_chans && size(Eval, 2) == num_chans && (num_chans > 1 || ndims(Eval) == 3)
        base_diag = (1 : (num_chans + 1) : num_chans^2)';
        all_indices = base_diag + (0 : num_epochs - 1) * num_chans^2;
        magnitudes = abs(double(Eval(all_indices(:))));
        all_evals_mat = reshape(magnitudes, num_chans, num_epochs);
    else
        all_evals_mat = abs(double(reshape(Eval, num_chans, num_epochs)));
        magnitudes = all_evals_mat(:);
    end

    tiny = realmin('double');
    max_mag = max(magnitudes);
    if max_mag > 0
        valid_mags = max(magnitudes, max(1e-12 * max_mag, tiny));
    else
        valid_mags = magnitudes(magnitudes > 0);
    end

    if isempty(valid_mags)
        optimalThreshold = (minThreshold + maxThreshold) / 2;
        maxSENSAIScore = 0;
        return;
    end
    log_Eig_val_all = log(valid_mags) + 100;

    if strcmpi(signal_type, 'meg')
        percentile_threshold = 99;
        is_meg = true;
    else
        percentile_threshold = 98;
        is_meg = false;
    end
    log_prctile = prctile(log_Eig_val_all(:), percentile_threshold);

    M = min(size(evecs_Template_cov, 2), SSI_top_PCs);
    Template_guess = evecs_Template_cov(:, 1:M);

    refCOV = real(refCOV);
    refCOV = (refCOV + refCOV') / 2;
    reg_val = trace(refCOV) / num_chans;
    refCOV_reg = 0.95 * refCOV + 0.05 * reg_val * eye(num_chans, 'like', refCOV);
    refCOV_reg = (refCOV_reg + refCOV_reg') / 2;
    T = refCOV_reg * Template_guess;

    % Precompute active_mask per epoch (identical to SENSAI.m)
    active_mat = false(num_chans, num_epochs);
    for ep = 1:num_epochs
        ev_ep = all_evals_mat(:, ep);
        active_mat(:, ep) = ev_ep > max(1e-7 * max(ev_ep), tiny);
    end

    % Memoize (epoch, num_bad) -> (signal_ssi, noise_ssi) across Brent steps.
    % Because superlevel sets {ev >= threshold_val & active_mask} are nested as
    % threshold_val varies, num_bad uniquely identifies the bad subset.
    cache_sig   = nan(num_epochs, num_chans + 1);
    cache_noise = nan(num_epochs, num_chans + 1);
    sig_dist    = zeros(1, num_epochs);
    noise_dist  = zeros(1, num_epochs);

    [optimalThreshold, negMaxSENSAIScore] = local_fminbnd(@eval_objective, minThreshold, maxThreshold, 1e-2);
    maxSENSAIScore = -negMaxSENSAIScore;

    function obj = eval_objective(artifact_threshold)
        T1 = (105 - artifact_threshold) / 100;
        threshold_val = exp(T1 * log_prctile - 100);

        for ep = 1:num_epochs
            ev = all_evals_mat(:, ep);
            act = active_mat(:, ep);
            bad_idx = (ev >= threshold_val) & act;
            col = sum(bad_idx) + 1;
            if isnan(cache_sig(ep, col))
                good_idx = (~bad_idx) & act;
                [s_val, n_val] = local_eval_epoch(ev, Evec(:, :, ep), bad_idx, good_idx, ...
                    refCOV_reg, T, Template_guess, is_meg, M);
                cache_sig(ep, col)   = s_val;
                cache_noise(ep, col) = n_val;
            end
            sig_dist(ep)   = cache_sig(ep, col);
            noise_dist(ep) = cache_noise(ep, col);
        end
        score = 100 * mean(sig_dist) - noise_multiplier * (100 * mean(noise_dist));
        % Quantize to 1e-10 so 1-ULP floating differences on flat SENSAI plateaus
        % do not diverge Brent/golden-section steps across unit scalings.
        obj = round(-score * 1e10) * 1e-10;
    end
end

function [sig_ssi, noise_ssi] = local_eval_epoch(ev, V_ep, bad_idx, good_idx, refCOV_reg, T, Template_guess, is_meg, M)
    num_bad  = sum(bad_idx);
    num_good = sum(good_idx);

    % Signal subspace similarity (matches SENSAI.m exactly)
    if num_good >= M
        Vg = V_ep(:, good_idx);
        dg = ev(good_idx);
        [Q1, ~] = qr(refCOV_reg * (Vg * (dg .* (Vg' * T))), 0);
        [Q2, ~] = qr(refCOV_reg * (Vg * (dg .* (Vg' * (refCOV_reg * Q1)))), 0);
        sig_ssi = abs(det(Q2' * Template_guess));
    else
        sig_ssi = 0;
    end

    % Noise subspace similarity (matches SENSAI.m with Rank-1 Dipolar Rhythm Guardrail)
    if is_meg
        if num_bad > 0
            [Qb, ~] = qr(refCOV_reg * V_ep(:, bad_idx), 0);
            s = svd(Qb' * Template_guess);
            noise_ssi = sum(s.^6);
        else
            noise_ssi = 0;
        end
    else
        if num_bad >= M
            Vb = V_ep(:, bad_idx);
            db = ev(bad_idx);
            [Q1, ~] = qr(refCOV_reg * (Vb * (db .* (Vb' * T))), 0);
            [Q2, ~] = qr(refCOV_reg * (Vb * (db .* (Vb' * (refCOV_reg * Q1)))), 0);
            nsi_det = abs(det(Q2' * Template_guess));
            [Qb, ~] = qr(refCOV_reg * Vb, 0);
            s_bad = svd(Qb' * Template_guess);
            noise_ssi = 0.88 * nsi_det + 0.12 * sum(s_bad.^6);
        elseif num_bad > 0
            [Qb, ~] = qr(refCOV_reg * V_ep(:, bad_idx), 0);
            s_bad = svd(Qb' * Template_guess);
            noise_ssi = 0.12 * sum(s_bad.^6);
        else
            noise_ssi = 0;
        end
    end
end
