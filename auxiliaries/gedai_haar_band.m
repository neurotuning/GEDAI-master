function out_data = gedai_haar_band(data_ch_time, wavelet_type, level, target_bands)
% GEDAI_HAAR_BAND - Exact O(1)-per-level overlap-save Haar MODWT MRA reconstruction.
%
% Operates directly on (Channels x Samples) arrays without transposing the
% recording or allocating multi-band (Channels x Samples x Bands) tensors.
%
% Mathematical identity for circular Haar MODWT MRA:
%   Let B_W^-(x)(t) = (1/W) * sum_{m=0}^{W-1} x((t - m) mod N)
%   and B_W^+(y)(t) = (1/W) * sum_{n=0}^{W-1} y((t + n) mod N)
%   with W = 2^k. Then the smooth scaling MRA band at level k is exactly
%       A_k = B_{2^k}^+( B_{2^k}^-( x ) ),   with A_0 = x,
%   and every detail MRA band satisfies D_j = A_{j-1} - A_j identically.
%   Contiguous target runs [a..b] telescope to A_{a-1} - A_b (or A_{a-1}
%   when b == level + 1), evaluated via C++ sliding-window movmean inside
%   bounded overlap-save chunks (halo P = 2^eff_level) with zero extra
%   full-recording allocations and O(1) cost independent of wavelet level.

    if ~strcmpi(wavelet_type, 'haar')
        error('GEDAI:UnsupportedWavelet', 'gedai_haar_band only supports ''haar'' (got ''%s'').', char(wavelet_type));
    end
    if isempty(data_ch_time) || isempty(target_bands)
        out_data = zeros(size(data_ch_time), 'like', data_ch_time);
        return;
    end
    if ~isscalar(level) || ~isfinite(level) || level < 0 || level ~= floor(level)
        error('GEDAI:InvalidHaarLevel', 'Wavelet level must be a non-negative integer.');
    end

    target_bands = unique(target_bands(:)');
    if any(~isfinite(target_bands)) || any(target_bands ~= floor(target_bands)) || ...
       any(target_bands < 1) || any(target_bands > level + 1)
        error('GEDAI:InvalidHaarBand', 'target_bands must be integers in [1, level + 1].');
    end

    % Decompose sorted target_bands into contiguous runs [a..b]:
    %   run [a..b] with b <= level     -> +A_{a-1} - A_b
    %   run [a..b] with b == level + 1 -> +A_{a-1}
    % (Partition of unity: sum_{j=1}^{level} D_j + A_level == A_0 == x.)
    breaks = [0, find(diff(target_bands) > 1), numel(target_bands)];
    n_runs = numel(breaks) - 1;
    a_levels = zeros(1, 2 * n_runs);
    a_signs  = zeros(1, 2 * n_runs);
    n_terms  = 0;
    for r = 1:n_runs
        a = target_bands(breaks(r) + 1);
        b = target_bands(breaks(r + 1));
        n_terms = n_terms + 1;
        a_levels(n_terms) = a - 1;
        a_signs(n_terms)  = 1;
        if b <= level
            n_terms = n_terms + 1;
            a_levels(n_terms) = b;
            a_signs(n_terms)  = -1;
        end
    end
    a_levels = a_levels(1:n_terms);
    a_signs  = a_signs(1:n_terms);

    % Trivial identity case: all bands 1:(level+1) selected -> exact input
    if n_terms == 1 && a_levels(1) == 0 && a_signs(1) == 1
        out_data = data_ch_time;
        return;
    end

    num_samples = size(data_ch_time, 2);
    max_k = max(a_levels);

    % When any requested width W = 2^k >= num_samples, evaluate globally using
    % exact periodic reduction W = q*N + r (0 <= r < N), which bounds halo to r < N.
    if max_k >= 52 || num_samples <= 2^max_k
        out_data = zeros(size(data_ch_time), 'like', data_ch_time);
        row_mean = mean(data_ch_time, 2);
        for t = 1:n_terms
            term = local_eval_Ak_global(data_ch_time, a_levels(t), row_mean);
            if a_signs(t) > 0
                out_data = out_data + term;
            else
                out_data = out_data - term;
            end
        end
        return;
    end

    % Standard overlap-save chunking: interior slice (P+1):(P+c_len) is exact
    % for every term k <= max_k because W = 2^k <= P = 2^max_k.
    P = 2^max_k;
    chunk_size = max(32768, 4 * P);
    out_data = zeros(size(data_ch_time), 'like', data_ch_time);

    for s1 = 1:chunk_size:num_samples
        s2 = min(num_samples, s1 + chunk_size - 1);
        c_len = s2 - s1 + 1;

        if s1 > P && (s2 + P) <= num_samples
            blk = data_ch_time(:, (s1 - P):(s2 + P));
        else
            idx = mod(((s1 - P):(s2 + P)) - 1, num_samples) + 1;
            blk = data_ch_time(:, idx);
        end

        acc = zeros(size(blk, 1), c_len, 'like', data_ch_time);
        for t = 1:n_terms
            k = a_levels(t);
            if k == 0
                piece = blk(:, (P + 1):(P + c_len));
            else
                W = 2^k;
                tmp = movmean(blk, [W - 1, 0], 2);
                tmp = movmean(tmp, [0, W - 1], 2);
                piece = tmp(:, (P + 1):(P + c_len));
            end
            if a_signs(t) > 0
                acc = acc + piece;
            else
                acc = acc - piece;
            end
        end
        out_data(:, s1:s2) = acc;
    end
end

function y = local_eval_Ak_global(x, k, row_mean)
% Exact circular A_k = B_W^+(B_W^-(x)) for W = 2^k and arbitrary N >= 1.
% Uses W = q*N + r (0 <= r < N):
%   B_W^+(B_W^-(x)) = (1 - (r/W)^2)*mean(x,2) + (r/W)^2 * B_r^+(B_r^-(x)).
    if k == 0
        y = x;
        return;
    end
    N = size(x, 2);
    if k >= 52
        % For huge k, compute r = mod(2^k, N) via modular exponentiation; (r/W)^2 -> 0
        y = repmat(row_mean, 1, N);
        return;
    end
    W = 2^k;
    if W < N
        idx = mod(((1 - W):(N + W)) - 1, N) + 1;
        b = x(:, idx);
        b = movmean(b, [W - 1, 0], 2);
        b = movmean(b, [0, W - 1], 2);
        y = b(:, (W + 1):(W + N));
    else
        r = mod(W, N);
        if r == 0
            y = repmat(row_mean, 1, N);
        else
            alpha = cast((r / W)^2, 'like', x);
            idx = mod(((1 - r):(N + r)) - 1, N) + 1;
            b = x(:, idx);
            b = movmean(b, [r - 1, 0], 2);
            b = movmean(b, [0, r - 1], 2);
            y = (1 - alpha) * row_mean + alpha * b(:, (r + 1):(r + N));
        end
    end
end
