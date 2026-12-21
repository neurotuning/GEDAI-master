% [Generalized Eigenvalue De-Artifacting Intrument (GEDAI)]
% PolyForm Noncommercial License 1.0.0
% https://polyformproject.org/licenses/noncommercial/1.0.0
%
% Copyright (C) [2025] Tomas Ros & Abele Michela
%             NeuroTuning Lab [ https://github.com/neurotuning ]
%             Center for Biomedical Imaging
%             University of Geneva
%             Switzerland
%
% For any questions, please contact:
% dr.t.ros@gmail.com

function [cleaned_data, artifacts_data, SENSAI_score, artifact_threshold_out, ENOVA] = GEDAI_per_band(eeg_data, srate, chanlocs, artifact_threshold_type, epoch_size, refCOV, optimization_type, parallelize, signal_type, minThreshold, maxThreshold, smoothing_window_seconds) %#ok<INUSD>
% GEDAI_PER_BAND - Generalized eigenvalue subspace denoising for a single band.
%
% Processes epochs in bounded chunks rather than allocating full-recording
% (C x C x N_epochs) COV/Evec/Eval arrays or duplicate continuous recording copies.
% Eigenvalues are screened in chunks via Cholesky whitening, eigenvectors are kept
% only for the <= 500 sampled epochs used by SENSAI_fminbnd, and artifact subtraction
% runs only on epochs whose eigenvalues reach the threshold.

    if isempty(eeg_data)
        error('Cannot process empty data');
    end
    if ~ismatrix(eeg_data)
        error('Input EEG data must be a 2D matrix (channels x samples).');
    end
    if ~isa(eeg_data, 'double') && ~isa(eeg_data, 'single')
        eeg_data = double(eeg_data);
    end

    C = size(eeg_data, 1);
    refCOV = cast(real(refCOV), 'like', eeg_data);
    refCOV = (refCOV + refCOV') / 2;

    if nargin < 7 || isempty(optimization_type), optimization_type = 'parabolic'; end
    if nargin < 8 || isempty(parallelize), parallelize = false; end
    if nargin < 9 || isempty(signal_type), signal_type = 'eeg'; end
    if nargin < 10 || isempty(minThreshold), minThreshold = 0; end
    if nargin < 11 || isempty(maxThreshold), maxThreshold = 12; end
    if nargin < 12 || isempty(smoothing_window_seconds), smoothing_window_seconds = Inf; end

    % Regularized reference covariance
    reg_val = trace(refCOV) / C;
    refCOV_reg = 0.95 * refCOV + 0.05 * reg_val * eye(C, 'like', refCOV);
    refCOV_reg = (refCOV_reg + refCOV_reg') / 2;

    % Noise multiplier from threshold specification
    if (ischar(artifact_threshold_type) || isstring(artifact_threshold_type)) && startsWith(char(artifact_threshold_type), 'auto')
        thr_str = char(artifact_threshold_type);
        if strcmp(thr_str, 'auto+'),      noise_multiplier = 1.5;
        elseif strcmp(thr_str, 'auto'),   noise_multiplier = 3;
        elseif strcmp(thr_str, 'auto-'),  noise_multiplier = 6;
        else,                             noise_multiplier = 3;
        end
    else
        if isnumeric(artifact_threshold_type), val = artifact_threshold_type;
        else,                                  val = str2double(artifact_threshold_type);
        end
        noise_multiplier = 10 - val;
    end
    if isnan(noise_multiplier), noise_multiplier = 3; end

    % Epoch geometry and reflection tail padding (without duplicating eeg_data)
    pnts_original = size(eeg_data, 2);
    epoch_samples = round(srate * epoch_size);
    remainder = rem(pnts_original, epoch_samples);
    if remainder ~= 0
        samples_to_pad = epoch_samples - remainder;
        pad_tail = local_reflect_pad(eeg_data, samples_to_pad);
    else
        samples_to_pad = 0;
        pad_tail = zeros(C, 0, 'like', eeg_data);
    end
    pnts_padded = pnts_original + samples_to_pad;
    N_epochs = pnts_padded / epoch_samples;
    N_epochs_2 = max(0, N_epochs - 1);

    % SENSAI subspace dimensionality (adaptive spectrum pre-scan for MEG)
    if strcmpi(signal_type, 'meg')
        is_meg = true;
        cov_pre = local_cov_padded_double(eeg_data, pad_tail);
        [~, D_pre] = eig(cov_pre, double(refCOV_reg));
        ev_pre = sort(diag(D_pre), 'descend');
        med_pre = median(ev_pre);
        if med_pre > 0, norm_ev = ev_pre / med_pre; else, norm_ev = ev_pre; end
        if numel(norm_ev) >= 3 && (norm_ev(3) > 200 || (norm_ev(1) > 0 && norm_ev(2) / norm_ev(1) > 0.20 && norm_ev(1) < 12000))
            SSI_top_PCs = min(3, C);
        else
            SSI_top_PCs = min(2, C);
        end
        pct_val = 99;
    elseif strcmpi(signal_type, 'eeg')
        is_meg = false;
        SSI_top_PCs = min(3, C);
        pct_val = 98;
    else
        error('GEDAI:UnknownSignalType', 'Unknown signal_type: %s', char(signal_type));
    end

    [Vs, Ds] = eig(refCOV_reg);
    [~, sidx] = sort(diag(Ds), 'descend');
    evecs_Template_cov = Vs(:, sidx(1:SSI_top_PCs));
    M_proj = min(size(evecs_Template_cov, 2), SSI_top_PCs);
    Template_guess = evecs_Template_cov(:, 1:M_proj);

    [R_chol, chol_flag] = chol(refCOV_reg, 'upper');
    has_page_ops = (exist('pagemtimes') ~= 0) && (exist('pageeig') ~= 0) && (exist('pagesvd') ~= 0); %#ok<EXIST>

    % Route sliding-window, grid-search, non-even epoch_samples, non-SPD refCOV, or <3-epoch calls to reference path
    use_fast_global = isinf(smoothing_window_seconds) && strcmpi(optimization_type, 'parabolic') && ...
                      (epoch_samples >= 2) && (rem(epoch_samples, 2) == 0) && ...
                      (N_epochs >= 3) && (chol_flag == 0) && has_page_ops;
    if ~use_fast_global
        [cleaned_data, artifacts_data, SENSAI_score, artifact_threshold_out, ENOVA] = ...
            local_chunked_reference_path(eeg_data, pad_tail, srate, epoch_size, ...
                noise_multiplier, refCOV, refCOV_reg, evecs_Template_cov, optimization_type, ...
                parallelize, signal_type, SSI_top_PCs, minThreshold, maxThreshold, smoothing_window_seconds);
        return;
    end

    % Exact 50%-overlap Hann weights for even epoch_samples >= 2 and N_epochs >= 3 (w1 + w2 == 1 everywhere)
    shifting = epoch_samples / 2;
    u = cast(1:epoch_samples, 'like', eeg_data);
    cos_w = 0.5 - 0.5 * cos(2 * u * pi / epoch_samples);
    w1_first = [ones(1, shifting, 'like', eeg_data), cos_w(shifting + 1:end)];
    w1_last  = [cos_w(1:shifting), ones(1, shifting, 'like', eeg_data)];

    % Deterministic subsampling RNG matching SENSAI_fminbnd
    max_opt_epochs = 500;
    if N_epochs > max_opt_epochs
        stream_s = RandStream('twister', 'Seed', 2);
        samp_epochs = randperm(stream_s, N_epochs, max_opt_epochs);
    else
        samp_epochs = 1:N_epochs;
    end

    % Streamed two-pass eigenvalue screening and subspace cleaning
    denom = epoch_samples - 1;
    R_inv = R_chol \ eye(C, 'like', refCOV_reg);
    bytes_el = 8 - 4 * double(isa(eeg_data, 'single'));
    per_ep_bytes = (C * epoch_samples + 2 * C * C) * bytes_el;
    chunk_ep = max(1, min(2048, floor((128 * 1024 * 1024) / max(per_ep_bytes, 1))));

    n_samp = numel(samp_epochs);
    samp_slot_of_epoch = zeros(1, N_epochs);
    samp_slot_of_epoch(samp_epochs) = 1:n_samp;
    Eval_samp = zeros(C, 1, n_samp, 'like', eeg_data);
    Evec_samp = zeros(C, C, n_samp, 'like', eeg_data);

    % Pass 1a: Stream 1 eigenvalues + exact Cholesky GEVD on sampled epochs for SENSAI_fminbnd
    is_single_in = isa(eeg_data, 'single');
    d_raw_1 = zeros(C, N_epochs, 'like', eeg_data);
    for ep1 = 1:chunk_ep:N_epochs
        ep2 = min(N_epochs, ep1 + chunk_ep - 1);
        n_ep = ep2 - ep1 + 1;
        X_3d = local_get_epochs(eeg_data, pad_tail, pnts_original, 0, epoch_samples, ep1, ep2);
        if is_single_in
            for k = 1:n_ep
                ck = cov(X_3d(:, :, k)');
                ck = (ck + ck') / 2;
                [~, Dk] = eig(ck, refCOV_reg, 'chol');
                d_raw_1(:, ep1 + k - 1) = diag(Dk);
            end
        else
            M = local_whitened_cov_pages(X_3d, R_inv, denom);
            d_raw_1(:, ep1:ep2) = reshape(pageeig(M), C, n_ep);
        end

        slots = samp_slot_of_epoch(ep1:ep2);
        samp_locs = find(slots > 0);
        for ii = 1:numel(samp_locs)
            k_loc = samp_locs(ii);
            sl = slots(k_loc);
            ck = cov(X_3d(:, :, k_loc)');
            ck = (ck + ck') / 2;
            [Vk, Dk] = eig(ck, refCOV_reg, 'chol');
            Evec_samp(:, :, sl) = Vk;
            Eval_samp(:, 1, sl) = diag(Dk);
        end
    end

    % Pass 1b: Stream 2 eigenvalues (shifted by epoch_samples / 2)
    d_raw_2 = zeros(C, N_epochs_2, 'like', eeg_data);
    for ep1 = 1:chunk_ep:N_epochs_2
        ep2 = min(N_epochs_2, ep1 + chunk_ep - 1);
        n_ep = ep2 - ep1 + 1;
        X_3d = local_get_epochs(eeg_data, pad_tail, pnts_original, shifting, epoch_samples, ep1, ep2);
        if is_single_in
            for k = 1:n_ep
                ck = cov(X_3d(:, :, k)');
                ck = (ck + ck') / 2;
                [~, Dk] = eig(ck, refCOV_reg, 'chol');
                d_raw_2(:, ep1 + k - 1) = diag(Dk);
            end
        else
            M = local_whitened_cov_pages(X_3d, R_inv, denom);
            d_raw_2(:, ep1:ep2) = reshape(pageeig(M), C, n_ep);
        end
    end

    % Optimize threshold via Brent's method on sampled epochs
    [artifact_threshold, ~] = SENSAI_fminbnd(minThreshold, maxThreshold, refCOV, ...
        Eval_samp, Evec_samp, noise_multiplier, [], evecs_Template_cov, signal_type, SSI_top_PCs);
    clear Eval_samp Evec_samp;
    artifact_threshold_out = repmat(artifact_threshold, 1, N_epochs);

    tiny = realmin('double');
    abs_d1_mat = abs(double(d_raw_1));
    abs_d1 = abs_d1_mat(:);
    abs_d2 = abs(double(d_raw_2(:)));
    T1 = (105 - double(artifact_threshold)) / 100;
    max_d1_all = max(abs_d1);
    if max_d1_all > 0
        vm1 = max(abs_d1, max(1e-12 * max_d1_all, tiny));
        lp1 = prctile(log(vm1) + 100, pct_val);
    else
        lp1 = 0;
    end
    max_d2_all = max(abs_d2);
    if max_d2_all > 0
        vm2 = max(abs_d2, max(1e-12 * max_d2_all, tiny));
        lp2 = prctile(log(vm2) + 100, pct_val);
    else
        lp2 = 0;
    end
    thresh_clean_1 = exp(T1 * lp1 - 100);
    thresh_clean_2 = exp(T1 * lp2 - 100);

    % Conservative screening margin (wider for single precision) + NaN-safe ~(val < thresh) matching clean_EEG
    % Conservative screening margin: thresh*(1 - cand_margin) < thresh ensures any epoch near
    % the threshold is routed to exact eig(ck, refCOV_reg, 'chol') before deciding removal.
    if isa(eeg_data, 'single')
        cand_margin = max(1e-4, double(64 * eps('single') * C));
        neg_tol     = max(1e-5, double(16 * eps('single') * C));
    else
        cand_margin = 1e-9;
        neg_tol     = 1e-11;
    end
    max_d1 = max(abs_d1_mat, [], 1);
    max_d2 = max(abs(double(d_raw_2)), [], 1);
    cand_bad_1 = ~(max_d1 < thresh_clean_1 * (1 - cand_margin));
    has_neg_1  = min(double(d_raw_1), [], 1) < -neg_tol * max(max_d1, 1e-300);
    low_rank_1 = sum(abs_d1_mat > max(2e-7 * max_d1, tiny), 1) < M_proj;
    bad_ep_2   = find(~(max_d2 < thresh_clean_2 * (1 - cand_margin)));
    clear d_raw_1 d_raw_2 abs_d1 abs_d2 abs_d1_mat max_d1 max_d2;

    % Pass 2a: Stream 1 SENSAI score + exact windowed Stream 1 reconstruction
    cleaned_data = zeros(C, pnts_original, 'like', eeg_data);
    any_removed = false;
    T_ref = refCOV_reg * Template_guess;
    sig_dist   = zeros(1, N_epochs);
    noise_dist = zeros(1, N_epochs);

    for ep1 = 1:chunk_ep:N_epochs
        ep2 = min(N_epochs, ep1 + chunk_ep - 1);
        n_ep = ep2 - ep1 + 1;
        X_3d = local_get_epochs(eeg_data, pad_tail, pnts_original, 0, epoch_samples, ep1, ep2);
        Xc = X_3d - mean(X_3d, 2);

        % When num_bad == 0, d >= 0, and >= M_proj active modes, B*V*D*V'*B == A = (Xc*Xc')/denom is exact
        clean_fast = (~is_single_in) & (~cand_bad_1(ep1:ep2)) & (~has_neg_1(ep1:ep2)) & (~low_rank_1(ep1:ep2));
        exact_mask = ~clean_fast;

        if any(clean_fast)
            cf_pos = find(clean_fast);
            n_f = numel(cf_pos);
            Xc_f = Xc(:, :, clean_fast);
            Y1 = pagemtimes(Xc_f, 'none', pagemtimes(Xc_f, 'transpose', Template_guess, 'none'), 'none') / denom;
            Q1 = zeros(C, M_proj, n_f, 'like', eeg_data);
            for k = 1:n_f
                [Q1(:, :, k), ~] = qr(Y1(:, :, k), 0);
            end
            Y2 = pagemtimes(Xc_f, 'none', pagemtimes(Xc_f, 'transpose', Q1, 'none'), 'none') / denom;
            for k = 1:n_f
                [Q2_k, ~] = qr(Y2(:, :, k), 0);
                sig_dist(ep1 + cf_pos(k) - 1) = abs(det(Q2_k' * Template_guess));
            end
            % Zero components removed -> noise_dist == 0 (matches v1.9 SENSAI.m)
        end

        if any(exact_mask)
            ex_pos = find(exact_mask);
            for ii = 1:numel(ex_pos)
                k_loc = ex_pos(ii);
                ep = ep1 + k_loc - 1;
                X_ep = X_3d(:, :, k_loc);
                ck = cov(X_ep');
                ck = (ck + ck') / 2;
                [Vk, Dk] = eig(ck, refCOV_reg, 'chol');
                ev_k = abs(double(diag(Dk)));

                [sig_dist(ep), noise_dist(ep)] = local_sensai_epoch( ...
                    ev_k, Vk, thresh_clean_1, refCOV_reg, T_ref, Template_guess, is_meg, M_proj);

                bad_cols = ~(ev_k < thresh_clean_1);
                if any(bad_cols)
                    any_removed = true;
                    Vf = Vk;
                    Vf(:, ~bad_cols) = 0;
                    X_3d(:, :, k_loc) = X_ep - refCOV_reg * (Vk * (Vf' * X_ep));
                end
            end
        end

        w_3d = repmat(reshape(cos_w, 1, epoch_samples, 1), 1, 1, n_ep);
        if ep1 == 1
            w_3d(1, 1:shifting, 1) = 1;
        end
        if ep2 == N_epochs
            w_3d(1, (shifting + 1):end, n_ep) = 1;
        end
        s_c1 = (ep1 - 1) * epoch_samples + 1;
        s_c2 = min(pnts_original, ep2 * epoch_samples);
        if s_c1 <= pnts_original
            X_flat = reshape(X_3d .* w_3d, C, []);
            cleaned_data(:, s_c1:s_c2) = X_flat(:, 1:(s_c2 - s_c1 + 1));
        end
    end

    % Pass 2b: Stream 2 exact cosine overlap-add + active-epoch artifact subtraction
    cand_bad_2 = false(1, N_epochs_2);
    cand_bad_2(bad_ep_2) = true;
    w2_3d = reshape(cos_w, 1, epoch_samples, 1);
    for ep1 = 1:chunk_ep:N_epochs_2
        ep2 = min(N_epochs_2, ep1 + chunk_ep - 1);
        X_3d = local_get_epochs(eeg_data, pad_tail, pnts_original, shifting, epoch_samples, ep1, ep2);
        if any(cand_bad_2(ep1:ep2))
            act_pos = find(cand_bad_2(ep1:ep2));
            for ii = 1:numel(act_pos)
                k_loc = act_pos(ii);
                X_ep = X_3d(:, :, k_loc);
                ck = cov(X_ep');
                ck = (ck + ck') / 2;
                [Vk, Dk] = eig(ck, refCOV_reg, 'chol');
                ev_k = abs(diag(Dk));
                bad_cols = ~(ev_k < thresh_clean_2);
                if any(bad_cols)
                    any_removed = true;
                    Vf = Vk;
                    Vf(:, ~bad_cols) = 0;
                    X_3d(:, :, k_loc) = X_ep - refCOV_reg * (Vk * (Vf' * X_ep));
                end
            end
        end
        s_c1 = shifting + (ep1 - 1) * epoch_samples + 1;
        s_c2 = min(pnts_original, shifting + ep2 * epoch_samples);
        if s_c1 <= pnts_original
            X_flat = reshape(X_3d .* w2_3d, C, []);
            cleaned_data(:, s_c1:s_c2) = cleaned_data(:, s_c1:s_c2) + X_flat(:, 1:(s_c2 - s_c1 + 1));
        end
    end

    if any_removed
        artifacts_data = eeg_data - cleaned_data;
        ENOVA = local_band_enova(cleaned_data, artifacts_data, epoch_samples);
    else
        artifacts_data = zeros(size(eeg_data), 'like', eeg_data);
        ENOVA = 0;
    end

    SENSAI_score = 100 * mean(sig_dist) - noise_multiplier * (100 * mean(noise_dist));
end

% =========================================================================
% HELPERS
% =========================================================================

function M = local_whitened_cov_pages(X_3d, R_inv, denom)
    Xc = X_3d - mean(X_3d, 2);
    A = pagemtimes(Xc, 'none', Xc, 'transpose') / denom;
    M = pagemtimes(pagemtimes(R_inv', A), R_inv);
    M = (M + pagetranspose(M)) / 2;
end

function X_3d = local_get_epochs(eeg_data, pad_tail, pnts_original, offset, epoch_samples, ep1, ep2)
    C = size(eeg_data, 1);
    n_ep = ep2 - ep1 + 1;
    s_start = offset + (ep1 - 1) * epoch_samples + 1;
    s_end   = offset + ep2 * epoch_samples;
    if s_end <= pnts_original
        X_3d = reshape(eeg_data(:, s_start:s_end), C, epoch_samples, n_ep);
    elseif s_start > pnts_original
        t1 = s_start - pnts_original;
        t2 = s_end   - pnts_original;
        X_3d = reshape(pad_tail(:, t1:t2), C, epoch_samples, n_ep);
    else
        seg = [eeg_data(:, s_start:pnts_original), pad_tail(:, 1:(s_end - pnts_original))];
        X_3d = reshape(seg, C, epoch_samples, n_ep);
    end
end

function [s_val, n_val] = local_sensai_epoch(ev, V, thr_val, refCOV_reg, T_ref, Template_guess, is_meg, M)
    % Exact rank-safe v1.9 SENSAI epoch score (matches SENSAI.m & SENSAI_fminbnd.m)
    tiny = realmin('double');
    ev_d = double(ev);
    active_mask = ev_d > max(1e-7 * max(ev_d), tiny);
    bad_idx  = (ev_d >= thr_val) & active_mask;
    good_idx = (~bad_idx) & active_mask;
    num_bad  = sum(bad_idx);
    num_good = sum(good_idx);

    if num_good >= M
        Vg = V(:, good_idx);
        dg = ev(good_idx);
        Y1 = refCOV_reg * (Vg * (dg .* (Vg' * T_ref)));
        [Q1, ~] = qr(Y1, 0);
        Y2 = refCOV_reg * (Vg * (dg .* (Vg' * (refCOV_reg * Q1))));
        [Qs, ~] = qr(Y2, 0);
        s_val = abs(det(Qs' * Template_guess));
    else
        s_val = 0;
    end

    if is_meg
        if num_bad > 0
            [Qb, ~] = qr(refCOV_reg * V(:, bad_idx), 0);
            sv = svd(Qb' * Template_guess);
            n_val = sum(sv .^ 6);
        else
            n_val = 0;
        end
    else
        if num_bad >= M
            Vb = V(:, bad_idx);
            db = ev(bad_idx);
            Y1 = refCOV_reg * (Vb * (db .* (Vb' * T_ref)));
            [Q1, ~] = qr(Y1, 0);
            Y2 = refCOV_reg * (Vb * (db .* (Vb' * (refCOV_reg * Q1))));
            [Qn, ~] = qr(Y2, 0);
            nsi_det = abs(det(Qn' * Template_guess));
            [Qb, ~] = qr(refCOV_reg * Vb, 0);
            s_bad = svd(Qb' * Template_guess);
            n_val = 0.88 * nsi_det + 0.12 * sum(s_bad .^ 6);
        elseif num_bad > 0
            [Qb, ~] = qr(refCOV_reg * V(:, bad_idx), 0);
            s_bad = svd(Qb' * Template_guess);
            n_val = 0.12 * sum(s_bad .^ 6);
        else
            n_val = 0;
        end
    end
end

function ENOVA = local_band_enova(cleaned_data, artifacts_data, epoch_samples)
    [C, P] = size(cleaned_data);
    num_ep = floor(P / epoch_samples);
    if num_ep <= 0
        ENOVA = 0;
        return;
    end
    n_el = C * epoch_samples;
    enova_ep = zeros(1, num_ep);
    blk = 256;
    for e1 = 1:blk:num_ep
        e2 = min(num_ep, e1 + blk - 1);
        nb = e2 - e1 + 1;
        s1 = (e1 - 1) * epoch_samples + 1;
        s2 = e2 * epoch_samples;
        orig_f = reshape(cleaned_data(:, s1:s2) + artifacts_data(:, s1:s2), n_el, nb);
        art_f  = reshape(artifacts_data(:, s1:s2), n_el, nb);
        vo = var(orig_f, 0, 1);
        va = var(art_f, 0, 1);
        valid = vo > 0;
        ratios = zeros(1, nb);
        ratios(valid) = va(valid) ./ vo(valid);
        enova_ep(e1:e2) = ratios;
    end
    ENOVA = mean(enova_ep);
end

function cov_mat = local_cov_padded_double(eeg_data, pad_tail)
    [C, P1] = size(eeg_data);
    P2 = size(pad_tail, 2);
    N = P1 + P2;
    if N <= 1
        cov_mat = zeros(C, C);
        return;
    end
    blk = 65536;
    sum_x = sum(double(pad_tail), 2);
    for c1 = 1:blk:P1
        c2 = min(P1, c1 + blk - 1);
        sum_x = sum_x + sum(double(eeg_data(:, c1:c2)), 2);
    end
    mu = sum_x / N;
    cov_mat = zeros(C, C);
    for c1 = 1:blk:P1
        c2 = min(P1, c1 + blk - 1);
        Z = double(eeg_data(:, c1:c2)) - mu;
        cov_mat = cov_mat + (Z * Z');
    end
    if P2 > 0
        Z2 = double(pad_tail) - mu;
        cov_mat = cov_mat + (Z2 * Z2');
    end
    cov_mat = cov_mat / (N - 1);
    cov_mat = (cov_mat + cov_mat') / 2;
end

function padding = local_reflect_pad(eeg_data, samples_to_pad)
    if samples_to_pad <= 0
        padding = zeros(size(eeg_data, 1), 0, 'like', eeg_data);
        return;
    end
    if size(eeg_data, 2) == 0
        error('Cannot pad empty EEG data.');
    end
    padding = zeros(size(eeg_data, 1), samples_to_pad, 'like', eeg_data);
    filled = 0;
    reflected_chunk = fliplr(eeg_data);
    while filled < samples_to_pad
        chunk_len = min(size(reflected_chunk, 2), samples_to_pad - filled);
        padding(:, filled + 1:filled + chunk_len) = reflected_chunk(:, 1:chunk_len);
        filled = filled + chunk_len;
    end
end

function chunk_size = local_sliding_chunk_size(num_channels, epoch_samples, epoch_size, eeg_data)
    bytes_per_scalar = 8;
    if isa(eeg_data, 'single'), bytes_per_scalar = 4; end
    time_limited_chunk_size = max(1, min(500, round(1000 / epoch_size)));
    estimated_scalars_per_epoch = (4 * num_channels * num_channels) + (4 * num_channels * epoch_samples);
    memory_limited_chunk_size = max(1, floor((256 * 1024 * 1024) / max(estimated_scalars_per_epoch * bytes_per_scalar, 1)));
    chunk_size = max(1, min(time_limited_chunk_size, memory_limited_chunk_size));
end

function [cleaned_data, artifacts_data, SENSAI_score, artifact_threshold_out, ENOVA] = ...
    local_chunked_reference_path(eeg_data, pad_tail, srate, epoch_size, ...
        noise_multiplier, refCOV, refCOV_reg, evecs_Template_cov, optimization_type, ...
        parallelize, signal_type, SSI_top_PCs, minThreshold, maxThreshold, smoothing_window_seconds)
% Fallback path for sliding-window thresholds, grid search, non-SPD custom refCOV,
% <3-epoch segments, or odd epoch_samples.

    pnts_original = size(eeg_data, 2);
    eeg_padded = [eeg_data, pad_tail];
    C = size(eeg_padded, 1);
    epoch_samples = round(srate * epoch_size);
    N_epochs = size(eeg_padded, 2) / epoch_samples;
    shifting = epoch_samples / 2;

    if isinf(smoothing_window_seconds)
        window_epochs = N_epochs;
        step_epochs = N_epochs;
        num_windows = 1;
    else
        window_epochs = max(1, round(smoothing_window_seconds / epoch_size));
        step_epochs = max(1, round(window_epochs / 2));
        if N_epochs <= window_epochs
            num_windows = 1;
            window_epochs = N_epochs;
        else
            num_windows = max(1, ceil((N_epochs - window_epochs) / step_epochs) + 1);
        end
    end

    window_centers = zeros(1, num_windows);
    optimal_threshold_per_window = zeros(1, num_windows);

    for w = 1:num_windows
        idx_start = (w - 1) * step_epochs + 1;
        idx_end = min(N_epochs, idx_start + window_epochs - 1);
        if w == num_windows && (idx_end - idx_start + 1) < window_epochs / 2 && num_windows > 1
            idx_start = max(1, N_epochs - window_epochs + 1);
            idx_end = N_epochs;
        end
        w_len = idx_end - idx_start + 1;
        window_centers(w) = (idx_start + idx_end) / 2;

        s1 = (idx_start - 1) * epoch_samples + 1;
        s2 = idx_end * epoch_samples;
        X_w = reshape(eeg_padded(:, s1:s2), C, epoch_samples, w_len);
        Evec_w = zeros(C, C, w_len, 'like', eeg_data);
        Eval_w = zeros(C, C, w_len, 'like', eeg_data);
        COV_w  = zeros(C, C, w_len, 'like', eeg_data);
        for i = 1:w_len
            ck = cov(X_w(:, :, i)');
            ck = (ck + ck') / 2;
            COV_w(:, :, i) = ck;
            [Evec_w(:, :, i), Eval_w(:, :, i)] = eig(ck, refCOV_reg, 'chol');
        end

        switch optimization_type
            case 'parabolic'
                opt_thr = SENSAI_fminbnd(minThreshold, maxThreshold, refCOV, Eval_w, Evec_w, ...
                    noise_multiplier, COV_w, evecs_Template_cov, signal_type, SSI_top_PCs);
            case 'grid'
                grid_vals = minThreshold:(1/3):maxThreshold;
                sig_sw = zeros(1, numel(grid_vals));
                noi_sw = zeros(1, numel(grid_vals));
                sen_sw = zeros(1, numel(grid_vals));
                if parallelize
                    parfor g = 1:numel(grid_vals)
                        [sig_sw(g), noi_sw(g), sen_sw(g)] = SENSAI(grid_vals(g), refCOV, Eval_w, Evec_w, ...
                            noise_multiplier, COV_w, evecs_Template_cov, signal_type, SSI_top_PCs);
                    end
                else
                    for g = 1:numel(grid_vals)
                        [sig_sw(g), noi_sw(g), sen_sw(g)] = SENSAI(grid_vals(g), refCOV, Eval_w, Evec_w, ...
                            noise_multiplier, COV_w, evecs_Template_cov, signal_type, SSI_top_PCs);
                    end
                end
                [~, sen_idx] = max(sen_sw);
                cp_idx = findchangepts(diff(smoothdata(noi_sw, "movmean", 6)), Statistic="mean", MaxNumChanges=2);
                if isempty(cp_idx), cp_idx = numel(grid_vals); end
                if sen_idx > cp_idx(1), opt_thr = grid_vals(cp_idx(1));
                else,                   opt_thr = grid_vals(sen_idx);
                end
            otherwise
                error('Unknown optimization_type: %s', char(optimization_type));
        end
        optimal_threshold_per_window(w) = opt_thr;
        if ~isinf(smoothing_window_seconds)
            clear X_w COV_w Evec_w Eval_w;
        end
    end

    if num_windows > 1
        if num_windows >= 3
            optimal_threshold_per_window = smoothdata(optimal_threshold_per_window, 'movmean', 3);
        end
        padded_centers    = [1, window_centers, N_epochs];
        padded_thresholds = [optimal_threshold_per_window(1), optimal_threshold_per_window, optimal_threshold_per_window(end)];
        [unique_centers, unique_idx] = unique(padded_centers);
        unique_thresholds = padded_thresholds(unique_idx);
        artifact_threshold_array = interp1(unique_centers, unique_thresholds, 1:N_epochs, 'makima');
    else
        artifact_threshold_array = repmat(optimal_threshold_per_window, 1, N_epochs);
    end
    artifact_threshold_array = max(minThreshold, min(maxThreshold, artifact_threshold_array));
    artifact_threshold_out = artifact_threshold_array;

    cosine_weights = create_cosine_weights(C, srate, epoch_size, 1);
    artifact_threshold_2 = (artifact_threshold_array(1:end - 1) + artifact_threshold_array(2:end)) / 2;
    if isempty(artifact_threshold_2), artifact_threshold_2 = artifact_threshold_array; end

    cleaned_1   = zeros(C, N_epochs * epoch_samples, 'like', eeg_data);
    artifacts_1 = zeros(C, N_epochs * epoch_samples, 'like', eeg_data);

    is_meg = strcmpi(signal_type, 'meg');
    if is_meg, pct_val = 99; else, pct_val = 98; end
    M_proj = min(size(evecs_Template_cov, 2), SSI_top_PCs);
    Template_guess = evecs_Template_cov(:, 1:M_proj);
    T_ref = refCOV_reg * Template_guess;
    mean_thresh = mean(artifact_threshold_array);

    if isinf(smoothing_window_seconds)
        % Reuse X_w, Eval_w, Evec_w already computed in the single global window above
        [cleaned_1, artifacts_1, artifact_threshold_out] = clean_EEG(X_w, srate, epoch_size, ...
            artifact_threshold_array, refCOV, Eval_w, Evec_w, cosine_weights, signal_type);
        [~, ~, SENSAI_score] = SENSAI(mean(artifact_threshold_out), refCOV, Eval_w, Evec_w, ...
            noise_multiplier, [], evecs_Template_cov, signal_type, SSI_top_PCs);
        clear X_w COV_w Evec_w Eval_w;
        chunk_size = max(1, N_epochs - 1);
    else
        % Sliding-window mode: memory-adaptive chunk size and per-chunk SENSAI tracker
        chunk_size = local_sliding_chunk_size(C, epoch_samples, epoch_size, eeg_data);
        sig_dist   = zeros(1, N_epochs);
        noise_dist = zeros(1, N_epochs);
        for c_start = 1:chunk_size:N_epochs
            c_end = min(N_epochs, c_start + chunk_size - 1);
            c_len = c_end - c_start + 1;
            s1 = (c_start - 1) * epoch_samples + 1;
            s2 = c_end * epoch_samples;
            X_c = reshape(eeg_padded(:, s1:s2), C, epoch_samples, c_len);
            Evec_c = zeros(C, C, c_len, 'like', eeg_data);
            Eval_c = zeros(C, C, c_len, 'like', eeg_data);
            ev_chunk = zeros(C, c_len, 'like', eeg_data);
            for i = 1:c_len
                ck = cov(X_c(:, :, i)');
                ck = (ck + ck') / 2;
                [Evec_c(:, :, i), Eval_c(:, :, i)] = eig(ck, refCOV_reg, 'chol');
                ev_chunk(:, i) = abs(diag(Eval_c(:, :, i)));
            end
            [cl_c, ar_c, ~] = clean_EEG(X_c, srate, epoch_size, artifact_threshold_array(c_start:c_end), ...
                refCOV, Eval_c, Evec_c, cosine_weights, signal_type, c_start, N_epochs);
            cleaned_1(:, s1:s2)   = cl_c;
            artifacts_1(:, s1:s2) = ar_c;

            tiny_c = realmin('double');
            ev_d_all = abs(double(ev_chunk(:)));
            max_ev_c = max(ev_d_all);
            if max_ev_c > 0
                vm_c = max(ev_d_all, max(1e-12 * max_ev_c, tiny_c));
                thr_c = ((105 - mean_thresh) / 100) * prctile(log(vm_c) + 100, pct_val);
            else
                thr_c = 0;
            end
            thr_val_c = exp(thr_c - 100);
            for i = 1:c_len
                [sig_dist(c_start + i - 1), noise_dist(c_start + i - 1)] = local_sensai_epoch( ...
                    ev_chunk(:, i), Evec_c(:, :, i), thr_val_c, refCOV_reg, T_ref, Template_guess, is_meg, M_proj);
            end
        end
        SENSAI_score = 100 * mean(sig_dist) - noise_multiplier * (100 * mean(noise_dist));
    end

    if N_epochs > 1
        eeg_2 = eeg_padded(:, (shifting + 1):(end - shifting));
        N_ep2 = N_epochs - 1;
        cleaned_2   = zeros(C, N_ep2 * epoch_samples, 'like', eeg_data);
        artifacts_2 = zeros(C, N_ep2 * epoch_samples, 'like', eeg_data);
        for c_start = 1:chunk_size:N_ep2
            c_end = min(N_ep2, c_start + chunk_size - 1);
            c_len = c_end - c_start + 1;
            s1 = (c_start - 1) * epoch_samples + 1;
            s2 = c_end * epoch_samples;
            X_c = reshape(eeg_2(:, s1:s2), C, epoch_samples, c_len);
            Evec_c = zeros(C, C, c_len, 'like', eeg_data);
            Eval_c = zeros(C, C, c_len, 'like', eeg_data);
            for i = 1:c_len
                ck = cov(X_c(:, :, i)');
                ck = (ck + ck') / 2;
                [Evec_c(:, :, i), Eval_c(:, :, i)] = eig(ck, refCOV_reg, 'chol');
            end
            [cl_c, ar_c] = clean_EEG(X_c, srate, epoch_size, artifact_threshold_2(c_start:c_end), ...
                refCOV, Eval_c, Evec_c, cosine_weights, signal_type, c_start, N_ep2);
            cleaned_2(:, s1:s2)   = cl_c;
            artifacts_2(:, s1:s2) = ar_c;
        end

        sz2 = size(cleaned_2, 2);
        if sz2 > 0
            se = sz2 - shifting;
            cleaned_2(:, 1:shifting)       = cleaned_2(:, 1:shifting)       .* cosine_weights(:, 1:shifting);
            cleaned_2(:, se + 1:end)       = cleaned_2(:, se + 1:end)       .* cosine_weights(:, (shifting + 1):end);
            artifacts_2(:, 1:shifting)     = artifacts_2(:, 1:shifting)     .* cosine_weights(:, 1:shifting);
            artifacts_2(:, se + 1:end)     = artifacts_2(:, se + 1:end)     .* cosine_weights(:, (shifting + 1):end);
            cleaned_1(:, shifting + 1:shifting + sz2)   = cleaned_1(:, shifting + 1:shifting + sz2)   + cleaned_2;
            artifacts_1(:, shifting + 1:shifting + sz2) = artifacts_1(:, shifting + 1:shifting + sz2) + artifacts_2;
        end
    end

    cleaned_data   = cleaned_1(:, 1:pnts_original);
    artifacts_data = artifacts_1(:, 1:pnts_original);
    ENOVA = local_band_enova(cleaned_data, artifacts_data, epoch_samples);
end
