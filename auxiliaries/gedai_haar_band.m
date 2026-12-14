function out_data = gedai_haar_band(data_ch_time, wavelet_type, level, target_bands)
% GEDAI_HAAR_BAND - Overlap-save Haar MODWT single- or multi-band reconstruction.
%
% Operates directly on (Channels x Samples) arrays without transposing the
% recording or allocating multi-band (Channels x Samples x Bands) tensors.
% Because Haar MODWT at level J has support <= 2^J samples on each side,
% a circular halo of P = 2^eff_level samples makes each interior chunk
% identical to global circular modwt + modwtmra.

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

    num_samples = size(data_ch_time, 2);
    eff_level = min(max(target_bands), level);

    % Evaluate globally when recording fits inside a single halo span
    if eff_level >= 52 || num_samples <= 2^eff_level
        out_data = local_eval_haar(data_ch_time, level, target_bands);
        return;
    end

    P = 2^eff_level;
    chunk_size = max(16384, 4 * P);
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

        res = local_eval_haar(blk, level, target_bands);
        out_data(:, s1:s2) = res(:, (P + 1):(P + c_len));
    end
end

function acc = local_eval_haar(blk, level, target_bands)
    n_cols = size(blk, 2);
    k  = cast(1 / sqrt(2),   'like', blk);
    hk = cast(0.5 / sqrt(2), 'like', blk);
    max_t = max(target_bands);
    max_j = min(max_t, level);

    acc = zeros(size(blk), 'like', blk);
    cur = blk;

    for j = 1:max_j
        s = mod(2^(j - 1), n_cols);

        if any(target_bands == j)
            if s == 0
                d = zeros(size(cur), 'like', cur);
                r = d;
            else
                d = ([cur(:, end - s + 1:end), cur(:, 1:end - s)] - cur) * k;
                r = hk * ([d(:, s + 1:end), d(:, 1:s)] - d);
            end
            for jr = (j - 1):-1:1
                sr = mod(2^(jr - 1), n_cols);
                if sr == 0
                    r = hk * (r + r);
                else
                    r = hk * (r + [r(:, sr + 1:end), r(:, 1:sr)]);
                end
            end
            acc = acc + r;
        end

        if j < max_t
            if s == 0
                cur = (cur + cur) * k;
            else
                cur = (cur + [cur(:, end - s + 1:end), cur(:, 1:end - s)]) * k;
            end
        end
    end

    if any(target_bands == (level + 1))
        r = cur;
        for jr = level:-1:1
            sr = mod(2^(jr - 1), n_cols);
            if sr == 0
                r = hk * (r + r);
            else
                r = hk * (r + [r(:, sr + 1:end), r(:, 1:sr)]);
            end
        end
        acc = acc + r;
    end
end
