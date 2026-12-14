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

function [SENSAI_score, SIGNAL_subspace_similarity, NOISE_subspace_similarity, mean_ENOVA, ENOVA_per_epoch] = SENSAI_basic(signal_data, noise_data, srate, epoch_size, refCOV, NOISE_multiplier, signal_type)
% SENSAI_BASIC - Calculates the Signal & Noise Subspace Alignment Index (SENSAI) from cleaned & artifact signals.
%
% Evaluates bounded epoch blocks directly on (signal_data, noise_data) to avoid allocating
% full-recording 3D epoched copies.

    if nargin < 7 || isempty(signal_type), signal_type = 'eeg'; end
    refCOV = real(refCOV);
    refCOV = (refCOV + refCOV') / 2;
    regularization_lambda = 0.05;
    reg_val = trace(refCOV) / length(refCOV);
    refCOV_reg = (1 - regularization_lambda) * refCOV + regularization_lambda * reg_val * eye(length(refCOV), 'like', refCOV);
    refCOV_reg = (refCOV_reg + refCOV_reg') / 2;

    num_chans = size(refCOV, 1);
    epoch_samples = round(srate * epoch_size);
    is_meg = strcmpi(signal_type, 'meg');

    if is_meg
        % Adaptive GEVD artifact spectrum pre-scan (streamed over 65536-sample blocks)
        cov_data_prescan = local_cov_sum_double(signal_data, noise_data);
        [~, D_gevd_prescan] = eig(cov_data_prescan, double(refCOV_reg));
        evals_prescan = sort(diag(D_gevd_prescan), 'descend');
        med_val_prescan = median(evals_prescan);
        if med_val_prescan > 0
            norm_evals = evals_prescan / med_val_prescan;
        else
            norm_evals = evals_prescan;
        end
        if length(norm_evals) >= 3 && (norm_evals(3) > 200 || (norm_evals(1) > 0 && norm_evals(2) / norm_evals(1) > 0.20 && norm_evals(1) < 12000))
            SSI_top_PCs = min(3, num_chans);
        else
            SSI_top_PCs = min(2, num_chans);
        end
    else
        SSI_top_PCs = min(3, num_chans);
    end

    [Vref, Dref] = eig(refCOV_reg);
    [~, idxRef] = sort(diag(Dref), 'descend');
    SSI_top_PCs = min(SSI_top_PCs, size(Vref, 2));
    basis_ref = Vref(:, idxRef(1:SSI_top_PCs));

    % Truncate to whole number of epochs
    pnts = size(signal_data, 2);
    num_epochs = floor(pnts / epoch_samples);

    SIGNAL_subspace_similarity_distribution = zeros(1, num_epochs);
    NOISE_subspace_similarity_distribution  = zeros(1, num_epochs);
    ENOVA_per_epoch                         = zeros(1, num_epochs);

    use_page_cov = (epoch_samples >= 2) && (exist('pagemtimes') ~= 0); %#ok<EXIST>
    n_el = num_chans * epoch_samples;
    per_ep_bytes = max(1, (2 * num_chans * num_chans + 2 * n_el) * 8);
    blk_ep = max(1, min(128, floor((256 * 1024 * 1024) / per_ep_bytes)));

    for e1 = 1:blk_ep:num_epochs
        e2 = min(num_epochs, e1 + blk_ep - 1);
        nb = e2 - e1 + 1;
        s1 = (e1 - 1) * epoch_samples + 1;
        s2 = e2 * epoch_samples;

        sig_ep = reshape(signal_data(:, s1:s2), num_chans, epoch_samples, nb);
        noi_ep = reshape(noise_data(:, s1:s2),  num_chans, epoch_samples, nb);

        orig_flat = reshape(sig_ep + noi_ep, n_el, nb);
        noi_flat  = reshape(noi_ep,          n_el, nb);
        ENOVA_per_epoch(e1:e2) = var(noi_flat, 0, 1) ./ var(orig_flat, 0, 1);

        if use_page_cov
            denom = epoch_samples - 1;
            sig_c = sig_ep - mean(sig_ep, 2);
            noi_c = noi_ep - mean(noi_ep, 2);
            C_sig = pagemtimes(sig_c, 'none', sig_c, 'transpose') / denom;
            C_sig = (C_sig + pagetranspose(C_sig)) / 2;
            C_noi = pagemtimes(noi_c, 'none', noi_c, 'transpose') / denom;
            C_noi = (C_noi + pagetranspose(C_noi)) / 2;
        end

        for k = 1:nb
            ep = e1 + k - 1;
            if use_page_cov
                cov_s = C_sig(:, :, k);
                cov_n = C_noi(:, :, k);
            else
                cov_s = cov(sig_ep(:, :, k)');
                cov_s = (cov_s + cov_s') / 2;
                cov_n = cov(noi_ep(:, :, k)');
                cov_n = (cov_n + cov_n') / 2;
            end

            [Vs, Ds] = eig(cov_s);
            [~, idxS] = sort(diag(Ds), 'descend');
            SIGNAL_subspace_similarity_distribution(ep) = prod(subspace_angles(Vs(:, idxS(1:SSI_top_PCs)), basis_ref));

            [Vn, Dn] = eig(cov_n);
            [~, idxN] = sort(diag(Dn), 'descend');
            basis_n = Vn(:, idxN(1:SSI_top_PCs));
            if is_meg
                s_n = svd(basis_n' * basis_ref);
                NOISE_subspace_similarity_distribution(ep) = sum(s_n .^ 6);
            else
                NOISE_subspace_similarity_distribution(ep) = prod(subspace_angles(basis_n, basis_ref));
            end
        end
    end

    mean_ENOVA = mean(ENOVA_per_epoch);
    SIGNAL_subspace_similarity = 100 * mean(SIGNAL_subspace_similarity_distribution);
    NOISE_subspace_similarity  = 100 * mean(NOISE_subspace_similarity_distribution);
    SENSAI_score = SIGNAL_subspace_similarity - NOISE_multiplier * NOISE_subspace_similarity;
end

function cov_mat = local_cov_sum_double(sig_data, noi_data)
    [C, N] = size(sig_data);
    if N <= 1
        cov_mat = zeros(C, C);
        return;
    end
    blk = 65536;
    sum_x = zeros(C, 1);
    for c1 = 1:blk:N
        c2 = min(N, c1 + blk - 1);
        sum_x = sum_x + sum(double(sig_data(:, c1:c2) + noi_data(:, c1:c2)), 2);
    end
    mu = sum_x / N;
    cov_mat = zeros(C, C);
    for c1 = 1:blk:N
        c2 = min(N, c1 + blk - 1);
        Z = double(sig_data(:, c1:c2) + noi_data(:, c1:c2)) - mu;
        cov_mat = cov_mat + (Z * Z');
    end
    cov_mat = cov_mat / (N - 1);
    cov_mat = (cov_mat + cov_mat') / 2;
end
