function results = run_gedai_tests()
% RUN_GEDAI_TESTS  Synthetic verification suite for GEDAI-master regression checks.
% Exercises scale invariance (uV vs V vs Tesla), zero-artifact & channel-permutation
% invariance, 3D epoched two-pass bad-channel recovery, sliding-window chunk-size
% invariance, ENOVA zero-variance guards, token-safe label matching, and wrappers.

this_dir = fileparts(mfilename('fullpath'));
plugin_dir = fileparts(this_dir);
addpath(plugin_dir);
addpath(fullfile(plugin_dir, 'auxiliaries'));
addpath(fullfile(plugin_dir, 'Fieldtrip and Brainstorm wrappers'));

tests = {
    'ScaleInvarianceEEG',           @test_scale_invariance_eeg;
    'SIUnitMEGAndOptimize',         @test_si_unit_meg_and_optimize;
    'NumBadZeroAndPermutation',     @test_num_bad_zero_and_permutation;
    'Epoched3DTwoPassBadChannels',  @test_epoched_3d_two_pass_bad_channels;
    'SlidingWindowChunkInvariance', @test_sliding_window_chunk_invariance;
    'ENOVAZeroVarianceGuard',       @test_enova_zero_variance_guard;
    'SafeLabelMatching',            @test_safe_label_matching;
    'WrappersAndREST',              @test_wrappers_and_rest;
    'JointMultiParamOptimize',      @test_joint_multiparam_optimize;
};

n_tests = size(tests, 1);
names = cell(n_tests, 1);
passed = false(n_tests, 1);
details = cell(n_tests, 1);

fprintf('===================================================================\n');
fprintf('  GEDAI-MASTER SYNTHETIC TEST SUITE (%d tests)\n', n_tests);
fprintf('===================================================================\n');

for k = 1:n_tests
    names{k} = tests{k, 1};
    t0 = tic;
    try
        msg = tests{k, 2}();
        passed(k) = true;
        details{k} = msg;
        fprintf('  [PASS] %-30s (%.2fs) - %s\n', names{k}, toc(t0), msg);
    catch ME
        passed(k) = false;
        details{k} = ME.message;
        fprintf('  [FAIL] %-30s (%.2fs) - %s\n', names{k}, toc(t0), ME.message);
    end
end

results = table(names, passed, details, 'VariableNames', {'Test', 'Passed', 'Detail'});
fprintf('Summary: %d/%d passed.\n', sum(passed), n_tests);
if ~all(passed)
    error('GEDAI:TestsFailed', '%d/%d synthetic tests failed.', sum(~passed), n_tests);
end
end

function [EEG, clean_sig, L_1020] = make_synthetic_19ch_eeg(duration_s, srate, seed)
rng(seed, 'twister');
L_data = load(fullfile(fileparts(fileparts(mfilename('fullpath'))), 'auxiliaries', 'fsavLEADFIELD_4_GEDAI.mat'), 'leadfield4GEDAI');
L = L_data.leadfield4GEDAI;
labels = {'Fp1','Fp2','F7','F3','Fz','F4','F8','T7','C3','Cz','C4','T8','P7','P3','Pz','P4','P8','O1','O2'};
tmpl = {L.electrodes.Name};
[~, loc_idx] = ismember(labels, tmpl);
L_1020 = L.Gain(loc_idx, :);

n_ch = numel(labels);
n_pnts = round(duration_s * srate);
t = (0:(n_pnts - 1)) / srate;

% Generate dipolar cortical activity through the 19-ch forward matrix + pink-like rhythms
n_src = size(L_1020, 2);
src_active = zeros(n_src, n_pnts);
dip_picks = round(linspace(1, n_src, 12));
for d = 1:numel(dip_picks)
    f0 = 6.0 + 1.5 * mod(d, 7);
    src_active(dip_picks(d), :) = sin(2 * pi * f0 * t + 0.7 * d) + 0.35 * randn(1, n_pnts);
end
clean_sig = L_1020 * src_active;
clean_sig = clean_sig / max(std(clean_sig(:)), realmin('double')) * 15.0; % ~15 uV RMS

% Add localized ocular + high-amplitude muscular/pop artifacts
blink_env = exp(-0.5 * ((t - 3.5) / 0.12).^2) + exp(-0.5 * ((t - 9.0) / 0.12).^2) + exp(-0.5 * ((t - 15.5) / 0.12).^2);
eog_topo = zeros(n_ch, 1); eog_topo([1 2 3 7]) = [1.0; 0.95; 0.45; 0.40];
emg_burst = (t > 5.0 & t < 7.0) .* randn(1, n_pnts);
emg_topo = zeros(n_ch, 1); emg_topo([8 12]) = [1.0; -0.8];

mixed = clean_sig + 120.0 * (eog_topo * blink_env) + 90.0 * (emg_topo * emg_burst) + 1.5 * randn(n_ch, n_pnts);

chanlocs = struct();
for i = 1:n_ch
    xyz = L.electrodes(loc_idx(i)).Loc * 1000;
    x = xyz(1); y = xyz(2); z = xyz(3);
    r3 = sqrt(x^2 + y^2 + z^2);
    sph_th = atan2d(y, x);
    sph_ph = asind(min(max(z / max(r3, realmin('double')), -1), 1));
    chanlocs(i).labels = labels{i};
    chanlocs(i).X = x; chanlocs(i).Y = y; chanlocs(i).Z = z;
    chanlocs(i).theta = -sph_th;
    chanlocs(i).radius = (90 - sph_ph) / 180;
    chanlocs(i).sph_theta = sph_th;
    chanlocs(i).sph_phi = sph_ph;
    chanlocs(i).sph_radius = r3;
    chanlocs(i).type = 'EEG';
end

EEG = struct('setname', 'synth19', 'srate', srate, 'nbchan', n_ch, 'pnts', n_pnts, ...
    'trials', 1, 'xmin', 0, 'xmax', (n_pnts - 1) / srate, 'times', t * 1000, ...
    'data', mixed, 'chanlocs', chanlocs, 'etc', struct(), 'event', [], 'epoch', [], ...
    'icasphere', [], 'icaweights', [], 'icawinv', [], 'icaact', [], 'ref', 'common', ...
    'chaninfo', struct());
end

function msg = test_scale_invariance_eeg()
[EEG, ~] = make_synthetic_19ch_eeg(20, 200, 42);
EEG_V  = EEG; EEG_V.data  = EEG.data * 1e-6;
EEG_mV = EEG; EEG_mV.data = EEG.data * 1e3;

[~, Out_1x, ~, s_1x] = evalc('GEDAI(EEG, ''auto'', 12, 0.5, ''precomputed'', false, false, inf, inf, ''eeg'', inf, ''AvgRef'', struct(''silent'', true));');
[~, Out_V,  ~, s_V]  = evalc('GEDAI(EEG_V, ''auto'', 12, 0.5, ''precomputed'', false, false, inf, inf, ''eeg'', inf, ''AvgRef'', struct(''silent'', true));');
[~, Out_mV, ~, s_mV] = evalc('GEDAI(EEG_mV, ''auto'', 12, 0.5, ''precomputed'', false, false, inf, inf, ''eeg'', inf, ''AvgRef'', struct(''silent'', true));');

err_V  = norm(Out_V.data * 1e6 - Out_1x.data, 'fro') / norm(Out_1x.data, 'fro');
err_mV = norm(Out_mV.data / 1e3 - Out_1x.data, 'fro') / norm(Out_1x.data, 'fro');
assert(err_V < 1e-9,  'Volt scale mismatch: rel_err=%.3e', err_V);
assert(err_mV < 1e-9, 'mV scale mismatch: rel_err=%.3e', err_mV);
assert(abs(s_V - s_1x) < 1e-6 && abs(s_mV - s_1x) < 1e-6, 'SENSAI score drifted across scales.');
msg = sprintf('relErr_V=%.2e, relErr_mV=%.2e', err_V, err_mV);
end

function msg = test_si_unit_meg_and_optimize()
rng(101, 'twister');
n_ch = 24; srate = 200; duration_s = 20; n_pnts = duration_s * srate;
t = (0:(n_pnts - 1)) / srate;
G_meg = randn(n_ch, 16) * 1e-12;
refCOV_T = G_meg * G_meg';
src = sin(2 * pi * 10 * t + (1:16)' * 0.4) + 0.3 * randn(16, n_pnts);
sig_T = G_meg * src;
sig_T = sig_T / max(std(sig_T(:)), realmin('double')) * 1e-13;
art_topo = zeros(n_ch, 1); art_topo(1:3) = [1; -0.6; 0.4];
art_T = 2e-12 * (art_topo * (exp(-0.5 * ((t - 5) / 0.2).^2) + (t > 11 & t < 13) .* randn(1, n_pnts)));
data_T = sig_T + art_T + 1e-14 * randn(n_ch, n_pnts);

chanlocs = struct();
for i = 1:n_ch
    az = 2 * pi * (i - 1) / n_ch;
    chanlocs(i).labels = sprintf('MEG%03d', i);
    chanlocs(i).X = 85 * cos(az); chanlocs(i).Y = 85 * sin(az); chanlocs(i).Z = 40;
    chanlocs(i).theta = -atan2d(chanlocs(i).Y, chanlocs(i).X);
    chanlocs(i).radius = 0.25;
    chanlocs(i).type = 'MEG';
end

EEG_T = struct('setname', 'meg_T', 'srate', srate, 'nbchan', n_ch, 'pnts', n_pnts, ...
    'trials', 1, 'xmin', 0, 'xmax', (n_pnts - 1) / srate, 'times', t * 1000, ...
    'data', data_T, 'chanlocs', chanlocs, 'etc', struct(), 'event', [], 'epoch', [], ...
    'icasphere', [], 'icaweights', [], 'icawinv', [], 'icaact', [], 'ref', 'none', 'chaninfo', struct());
EEG_fT = EEG_T; EEG_fT.data = data_T * 1e13;
refCOV_norm = refCOV_T / trace(refCOV_T);

[~, Out_T_a,  ~, ~, ~, ~, en_T]  = evalc('GEDAI(EEG_T,  ''auto'',     12, 0.5, refCOV_T,    false, false, inf, inf, ''meg'', inf, ''None'', struct(''silent'', true));');
[~, Out_fT_a]                    = evalc('GEDAI(EEG_fT, ''auto'',     12, 0.5, refCOV_norm, false, false, inf, inf, ''meg'', inf, ''None'', struct(''silent'', true));');
[~, Out_T_o,  ~, ~, ~, ~, en_To] = evalc('GEDAI(EEG_T,  ''optimize'', 12, 0.5, refCOV_T,    false, false, inf, inf, ''meg'', inf, ''None'', struct(''silent'', true));');
[~, Out_fT_o]                    = evalc('GEDAI(EEG_fT, ''optimize'', 12, 0.5, refCOV_norm, false, false, inf, inf, ''meg'', inf, ''None'', struct(''silent'', true));');

assert(all(isfinite(Out_T_a.data(:))) && en_T > 0 && en_T < 0.95, 'Invalid MEG auto output/ENOVA=%.3f', en_T);
assert(all(isfinite(Out_T_o.data(:))) && en_To > 0 && en_To < 0.95, 'Invalid MEG optimize output/ENOVA=%.3f', en_To);
err_auto = norm(Out_T_a.data * 1e13 - Out_fT_a.data, 'fro') / norm(Out_fT_a.data, 'fro');
err_opt  = norm(Out_T_o.data * 1e13 - Out_fT_o.data, 'fro') / norm(Out_fT_o.data, 'fro');
assert(err_auto < 1e-8 && err_opt < 1e-8, 'SI MEG invariance failed: auto=%.3e opt=%.3e', err_auto, err_opt);

% Verify 'optimize' (with silent=false so bayesopt runs) is deterministic and preserves caller RNG
rng(123, 'twister'); expected_r = rand();
rng(123, 'twister');
[~, Out_det1] = evalc('GEDAI(EEG_T, ''optimize'', 12, 0.5, refCOV_T, false, false, inf, inf, ''meg'', inf, ''None'', struct(''silent'', false));');
assert(isequal(rand(), expected_r), 'Caller RNG state was modified by bayesopt.');
rng(999, 'twister');
[~, Out_det2] = evalc('GEDAI(EEG_T, ''optimize'', 12, 0.5, refCOV_T, false, false, inf, inf, ''meg'', inf, ''None'', struct(''silent'', false));');
det_err = norm(Out_det1.data - Out_det2.data, 'fro') / max(norm(Out_det1.data, 'fro'), realmin('double'));
assert(det_err < 1e-12 && Out_det1.etc.GEDAI.optimal_auto_scale == Out_det2.etc.GEDAI.optimal_auto_scale, ...
    'BayesOpt optimize not deterministic across caller seeds: det_err=%.3e', det_err);

msg = sprintf('ENOVA=%.3f, err_auto=%.2e, err_opt=%.2e, bo_det=%.1e', en_T, err_auto, err_opt, det_err);
end

function msg = test_num_bad_zero_and_permutation()
rng(7, 'twister');
[EEG, ~, L_1020] = make_synthetic_19ch_eeg(12, 200, 7);
refCOV = L_1020 * L_1020';
refCOV = refCOV / trace(refCOV);
[Vs, Ds] = eig(refCOV); [~, si] = sort(diag(Ds), 'descend');
Template = Vs(:, si(1:3));

n_ch = EEG.nbchan; n_ep = 5;
Eval = zeros(n_ch, n_ch, n_ep); Evec = zeros(n_ch, n_ch, n_ep); COV = zeros(n_ch, n_ch, n_ep);
for e = 1:n_ep
    Eval(:, :, e) = diag(0.5 + rand(n_ch, 1));
    [Q, ~] = qr(randn(n_ch));
    Evec(:, :, e) = Q;
    COV(:, :, e) = eye(n_ch);
end

[~, nsi_eeg, ~] = SENSAI(-6, refCOV, Eval, Evec, 3, COV, Template, 'eeg', 3);
assert(abs(nsi_eeg) < 1e-12, 'SENSAI EEG noise similarity expected 0 when num_bad==0, got %.3e', nsi_eeg);

zero_noise = zeros(n_ch, 1000);
[~, ~, nsi_basic_eeg] = SENSAI_basic(EEG.data(:, 1:1000), zero_noise, EEG.srate, 1, refCOV, 3, 'eeg');
[~, ~, nsi_basic_meg] = SENSAI_basic(EEG.data(:, 1:1000), zero_noise, EEG.srate, 1, refCOV, 3, 'meg');
assert(abs(nsi_basic_eeg) < 1e-12 && abs(nsi_basic_meg) < 1e-12, 'SENSAI_basic expected 0 noise similarity on zero noise.');

perm = randperm(n_ch);
[~, inv_perm] = sort(perm);
EEG_p = EEG;
EEG_p.data = EEG.data(perm, :);
EEG_p.chanlocs = EEG.chanlocs(perm);

[~, Out_orig] = evalc('GEDAI(EEG,   ''auto'', 12, 0.5, ''precomputed'', false, false, inf, inf, ''eeg'', inf, ''AvgRef'', struct(''silent'', true));');
[~, Out_perm] = evalc('GEDAI(EEG_p, ''auto'', 12, 0.5, ''precomputed'', false, false, inf, inf, ''eeg'', inf, ''AvgRef'', struct(''silent'', true));');
rel_err = norm(Out_perm.data(inv_perm, :) - Out_orig.data, 'fro') / norm(Out_orig.data, 'fro');
assert(rel_err < 1e-9, 'Permutation invariance failed: rel_err=%.3e', rel_err);
msg = sprintf('nsi_zero=%.1e, perm_relErr=%.2e', nsi_eeg, rel_err);
end

function msg = test_epoched_3d_two_pass_bad_channels()
[EEG, ~] = make_synthetic_19ch_eeg(15, 200, 19);
n_ep = 15; ep_len = 200;
data_3d = reshape(EEG.data(:, 1:(n_ep * ep_len)), EEG.nbchan, ep_len, n_ep);
rng(99, 'twister');
data_3d(4, :, :) = data_3d(4, :, :) + 500.0 * randn(1, ep_len, n_ep); % noisy F3
data_3d(9, :, :) = 0.0; % flat C3

EEG3 = EEG;
EEG3.data = data_3d;
EEG3.pnts = ep_len;
EEG3.trials = n_ep;
EEG3.xmax = (ep_len - 1) / EEG3.srate;

[~, Out_clean, Out_art] = evalc('GEDAI(EEG3, ''auto'', 12, 0.5, ''precomputed'', false, false, inf, 0.85, ''eeg'', inf, ''AvgRef'', struct(''silent'', true));');
assert(ndims(Out_clean.data) == 3 && isequal(size(Out_clean.data), size(data_3d)), 'Output is not 3D epoched!');
bad_rm = sort(Out_clean.etc.GEDAI.bad_channels_removed(:)');
assert(ismember(4, bad_rm) && ismember(9, bad_rm), 'Failed to detect both bad channels (4,9); got [%s]', num2str(bad_rm));

% Check reconstruction invariant in final AvgRef space: ref(input) == clean + artifacts
X_in_2d = reshape(double(data_3d), EEG3.nbchan, []);
n = EEG3.nbchan;
R = eye(n) - ones(n) / (n + 1);
ref_orig = reshape(R * X_in_2d, size(data_3d));
recon_err = norm(reshape(ref_orig - (Out_clean.data + Out_art.data), n, []), 'fro') / norm(reshape(ref_orig, n, []), 'fro');
assert(recon_err < 1e-9, '3D two-pass invariant clean+art==ref(orig) violated: %.3e', recon_err);
msg = sprintf('bad=[%s], recon_err=%.2e', num2str(bad_rm), recon_err);
end

function msg = test_sliding_window_chunk_invariance()
[EEG, ~, L_1020] = make_synthetic_19ch_eeg(40, 200, 11);
refCOV = L_1020 * L_1020';
refCOV = refCOV / trace(refCOV);
n_ch = EEG.nbchan; srate = EEG.srate; ep_s = 200; n_ep = 20;
X_ep = reshape(EEG.data(:, 1:(n_ep * ep_s)), n_ch, ep_s, n_ep);
reg_r = 0.95 * refCOV + 0.05 * (trace(refCOV) / n_ch) * eye(n_ch);
Eval = zeros(n_ch, n_ch, n_ep); Evec = zeros(n_ch, n_ch, n_ep);
for e = 1:n_ep
    C = cov(X_ep(:, :, e)'); C = (C + C') / 2;
    [Evec(:, :, e), Eval(:, :, e)] = eig(C, reg_r, 'chol');
end
mags = abs(double(Eval(bsxfun(@plus, (1:(n_ch+1):n_ch^2)', (0:n_ep-1)*n_ch^2))));
mags = mags(:);
lp = prctile(log(max(mags, max(1e-12*max(mags), realmin('double')))) + 100, 98);
cw = create_cosine_weights(n_ch, srate, 1.0, 1);
thr_vec = linspace(6.0, 7.5, n_ep);

[c_full, ~] = clean_EEG(X_ep, srate, 1.0, thr_vec, refCOV, Eval, Evec, cw, 'eeg', 1, n_ep, -4, lp);
[c_a, ~] = clean_EEG(X_ep(:, :, 1:10),  srate, 1.0, thr_vec(1:10),  refCOV, Eval(:, :, 1:10),  Evec(:, :, 1:10),  cw, 'eeg', 1,  n_ep, -4, lp);
[c_b, ~] = clean_EEG(X_ep(:, :, 11:20), srate, 1.0, thr_vec(11:20), refCOV, Eval(:, :, 11:20), Evec(:, :, 11:20), cw, 'eeg', 11, n_ep, -4, lp);
chunk_err = norm([c_a, c_b] - c_full, 'fro') / norm(c_full, 'fro');
assert(chunk_err < 1e-11, 'Chunked clean_EEG mismatch: %.3e', chunk_err);

% Sliding window on 40s EEG at 1x and 1e-6x
EEG_v = EEG; EEG_v.data = EEG.data * 1e-6;
[~, Out_1x] = evalc('GEDAI(EEG,   ''auto'', 12, 0.5, ''precomputed'', false, false, inf, inf, ''eeg'', 10, ''AvgRef'', struct(''silent'', true));');
[~, Out_v]  = evalc('GEDAI(EEG_v, ''auto'', 12, 0.5, ''precomputed'', false, false, inf, inf, ''eeg'', 10, ''AvgRef'', struct(''silent'', true));');
sw_scale_err = norm(Out_v.data * 1e6 - Out_1x.data, 'fro') / norm(Out_1x.data, 'fro');
assert(all(isfinite(Out_1x.data(:))) && sw_scale_err < 1e-9, 'Sliding-window scale error: %.3e', sw_scale_err);
msg = sprintf('chunk_err=%.2e, sw_scale_err=%.2e', chunk_err, sw_scale_err);
end

function msg = test_enova_zero_variance_guard()
[EEG, clean_sig, L_1020] = make_synthetic_19ch_eeg(15, 200, 23);
rng(23, 'twister');
t = (0:(EEG.pnts - 1)) / EEG.srate;
% Use clean dipolar brain + realistic single-channel artifact (~6x channel RMS = 90 uV
% over 4..8s so AvgRef leakage ~4.7 uV stays well below 15 uV brain RMS on clean channels),
% and zero out an entire 1s epoch (2..3s) with lowcut=0 so var_orig_2d(:,3) is identically 0.
EEG.data = clean_sig + 1.0 * randn(size(clean_sig));
EEG.data(2, t >= 4.0 & t < 8.0) = EEG.data(2, t >= 4.0 & t < 8.0) + 90.0 * randn(1, sum(t >= 4.0 & t < 8.0));
EEG.data(:, 401:600) = 0.0;

[~, Out_clean, ~, ~, ~, ~, ~, ~, ~, ~, enova_ch] = evalc('GEDAI(EEG, ''auto'', 12, 0, ''precomputed'', false, false, inf, inf, ''eeg'', inf, ''AvgRef'', struct(''silent'', true));');
assert(numel(enova_ch) == EEG.nbchan && all(isfinite(enova_ch)) && all(isfinite(Out_clean.data(:))), 'ENOVA_per_channel poisoned by NaN/Inf or wrong shape.');
assert(enova_ch(2) > 0.08 && enova_ch(2) > 2.5 * median(enova_ch), ...
    'Expected noisy channel 2 ENOVA to stand out (>0.08 & >2.5x median), got %.3f (med=%.3f)', enova_ch(2), median(enova_ch));

% Also verify an all-flat channel (zero across all epochs, no AvgRef mixing) yields 0 cleanly
EEG_flat = EEG;
EEG_flat.data(19, :) = 0.0;
refCOV_raw = (L_1020 * L_1020'); refCOV_raw = refCOV_raw / trace(refCOV_raw);
[~, Out_flat, ~, ~, ~, ~, ~, ~, ~, ~, enova_flat] = evalc('GEDAI(EEG_flat, ''auto'', 12, 0, refCOV_raw, false, false, inf, inf, ''meg'', inf, ''None'', struct(''silent'', true));');
assert(numel(enova_flat) == EEG_flat.nbchan && all(isfinite(enova_flat)) && all(isfinite(Out_flat.data(:))) && enova_flat(19) == 0, ...
    'All-flat channel ENOVA should be finite and 0, got %.3e', enova_flat(19));

msg = sprintf('all_finite=true, ch2_enova=%.3f (med=%.3f), flat_ch19=%.1f', enova_ch(2), median(enova_ch), enova_flat(19));
end

function msg = test_safe_label_matching()
[EEG, ~] = make_synthetic_19ch_eeg(10, 200, 31);

% Case 1: BIDS/EDF formatted standard names must still match precomputed 10-05 template
EEG_bids = EEG;
EEG_bids.chanlocs(1).labels = 'EEG Fp1-REF';
EEG_bids.chanlocs(10).labels = 'EEG Cz-LE';
[~, Out_bids] = evalc('GEDAI(EEG_bids, ''auto'', 12, 0.5, ''auto'', false, false, inf, inf, ''eeg'', inf, ''AvgRef'', struct(''silent'', true));');
assert(strcmp(Out_bids.etc.GEDAI.leadfield_method, 'precomputed'), 'Expected BIDS-prefixed 10-20 to match precomputed, got %s', Out_bids.etc.GEDAI.leadfield_method);

% Case 2: 'C10' must NOT substring-match 'C1'
EEG_c10 = EEG;
EEG_c10.chanlocs(9).labels = 'C10';
[~, Out_c10] = evalc('GEDAI(EEG_c10, ''auto'', 12, 0.5, ''auto'', false, false, inf, inf, ''eeg'', inf, ''AvgRef'', struct(''silent'', true));');
assert(strcmp(Out_c10.etc.GEDAI.leadfield_method, 'projection'), 'C10 falsely matched template as %s', Out_c10.etc.GEDAI.leadfield_method);

% Case 3: 'EOG_Fp1' must NOT substring-match 'Fp1'
EEG_aux = EEG;
EEG_aux.chanlocs(1).labels = 'EOG_Fp1';
[~, Out_aux] = evalc('GEDAI(EEG_aux, ''auto'', 12, 0.5, ''auto'', false, false, inf, inf, ''eeg'', inf, ''AvgRef'', struct(''silent'', true));');
assert(strcmp(Out_aux.etc.GEDAI.leadfield_method, 'projection'), 'EOG_Fp1 falsely matched template as %s', Out_aux.etc.GEDAI.leadfield_method);

msg = 'BIDS->precomputed; C10 & EOG_Fp1->projection';
end

function msg = test_wrappers_and_rest()
[EEG, ~] = make_synthetic_19ch_eeg(12, 200, 55);

% 1. 'interpolated' alias must invoke 3D dipole projection even on 10-20 labels
[~, Out_interp] = evalc('GEDAI(EEG, ''auto'', 12, 0.5, ''interpolated'', false, false, inf, inf, ''eeg'', inf, ''AvgRef'', struct(''silent'', true));');
assert(strcmp(Out_interp.etc.GEDAI.leadfield_method, 'projection'), '''interpolated'' did not select projection: %s', Out_interp.etc.GEDAI.leadfield_method);

% 2. 'optimize' with REST reference must run and preserve REST metadata
[~, Out_rest] = evalc('GEDAI(EEG, ''optimize'', 12, 0.5, ''precomputed'', false, false, inf, inf, ''eeg'', inf, ''REST'', struct(''silent'', true));');
assert(strcmpi(Out_rest.ref, 'REST') && all(isfinite(Out_rest.data(:))), 'REST + optimize failed.');

% 3. ft_denoise_gedai without cfg.dataset on in-memory FieldTrip struct
ft_data = struct();
ft_data.label = {EEG.chanlocs.labels}';
ft_data.fsample = EEG.srate;
ft_data.trial = {EEG.data(:, 1:1200), EEG.data(:, 1201:2400)};
t_tr = (0:1199) / EEG.srate;
ft_data.time = {t_tr, t_tr};
ft_elec = struct();
ft_elec.label = ft_data.label;
ft_elec.chanpos = [[EEG.chanlocs.X]' [EEG.chanlocs.Y]' [EEG.chanlocs.Z]'];
ft_data.elec = ft_elec;
cfg = struct('signal_type', 'eeg', 'lowcut_frequency', 0.5, 'parallel', false);
[~, ft_clean] = evalc('ft_denoise_gedai(cfg, ft_data);');
assert(numel(ft_clean.trial) == 2 && isequal(size(ft_clean.trial{1}), [EEG.nbchan, 1200]) && all(isfinite(ft_clean.trial{1}(:))), 'ft_denoise_gedai in-memory test failed.');

% 4. Static checkcode check on wrappers (no syntax errors)
p_dir = fileparts(fileparts(mfilename('fullpath')));
issues_bst = checkcode(fullfile(p_dir, 'Fieldtrip and Brainstorm wrappers', 'process_gedai.m'));
issues_ft  = checkcode(fullfile(p_dir, 'Fieldtrip and Brainstorm wrappers', 'ft_denoise_gedai.m'));
assert(isempty(strfind(strjoin({issues_bst.message}, ';'), 'Parse error')) && isempty(strfind(strjoin({issues_ft.message}, ';'), 'Parse error')), 'Syntax issue in wrapper!'); %#ok<STREMP>

msg = 'interpolated=projection, REST+optimize OK, ft_denoise in-memory OK';
end

function msg = test_joint_multiparam_optimize()
[EEG, ~] = make_synthetic_19ch_eeg(35, 200, 77);

% 1. Exercise all three 1D 'optimize' modes (silent=true fast grid check)
[~, O_str] = evalc('GEDAI(EEG, ''optimize'', 12,          0.5, ''precomputed'', false, false, inf, inf, ''eeg'', Inf,        ''AvgRef'', struct(''silent'', true));');
[~, O_ep]  = evalc('GEDAI(EEG, ''auto'',     ''optimize'', 0.5, ''precomputed'', false, false, inf, inf, ''eeg'', Inf,        ''AvgRef'', struct(''silent'', true));');
[~, O_win] = evalc('GEDAI(EEG, ''auto'',     12,          0.5, ''precomputed'', false, false, inf, inf, ''eeg'', ''optimize'', ''AvgRef'', struct(''silent'', true));');

assert(all(isfinite(O_str.data(:))) && isequal(O_str.etc.GEDAI.optimized_params, {'strength'}), '1D strength metadata mismatch');
assert(all(isfinite(O_ep.data(:)))  && isequal(O_ep.etc.GEDAI.optimized_params, {'epoch_size'}), '1D epoch_size metadata mismatch');
assert(all(isfinite(O_win.data(:))) && isequal(O_win.etc.GEDAI.optimized_params, {'sliding_window'}), '1D sliding_window metadata mismatch');

% 2. 2D optimize (strength + sliding_window) + history string check
[~, O_2d] = evalc('GEDAI(EEG, ''optimize'', 12, 0.5, ''precomputed'', false, false, inf, inf, ''eeg'', ''optimize'', ''AvgRef'', struct(''silent'', true));');
assert(all(isfinite(O_2d.data(:))) && isequal(O_2d.etc.GEDAI.optimized_params, {'strength', 'sliding_window'}), '2D optimized_params mismatch');
assert(contains(O_2d.history, '''optimize'''), 'History com missing optimize keyword in 2D mode.');

% 3. Full 3D BayesOpt (silent=false) + scale invariance + determinism + caller RNG preservation
EEG_v = EEG; EEG_v.data = EEG.data * 1e-6;
rng(2026, 'twister'); expected_r = rand();
rng(2026, 'twister');
[~, O_3d_a] = evalc('GEDAI(EEG,   ''optimize'', ''optimize'', 0.5, ''precomputed'', false, false, inf, inf, ''eeg'', ''optimize'', ''AvgRef'', struct(''silent'', false));');
assert(isequal(rand(), expected_r), 'Caller RNG state was modified by 3D joint bayesopt.');
rng(999, 'twister');
[~, O_3d_b] = evalc('GEDAI(EEG_v, ''optimize'', ''optimize'', 0.5, ''precomputed'', false, false, inf, inf, ''eeg'', ''optimize'', ''AvgRef'', struct(''silent'', false));');

assert(isequal(O_3d_a.etc.GEDAI.optimized_params, {'strength', 'epoch_size', 'sliding_window'}), '3D optimized_params mismatch');
rel_scale_3d = norm(O_3d_b.data * 1e6 - O_3d_a.data, 'fro') / norm(O_3d_a.data, 'fro');
assert(rel_scale_3d < 1e-8, '3D Joint BayesOpt scale+determinism mismatch: %.3e', rel_scale_3d);

% 4. Static checkcode check on GUI & BayesOpt helper (no Parse errors)
p_dir = fileparts(fileparts(mfilename('fullpath')));
issues_gui = checkcode(fullfile(p_dir, 'pop_GEDAI.m'));
issues_bo  = checkcode(fullfile(p_dir, 'auxiliaries', 'GEDAI_bayesopt_params.m'));
assert(isempty(strfind(strjoin({issues_gui.message}, ';'), 'Parse error')) && isempty(strfind(strjoin({issues_bo.message}, ';'), 'Parse error')), 'Syntax error in pop_GEDAI or GEDAI_bayesopt_params!'); %#ok<STREMP>

msg = sprintf('1D/2D/3D OK, 3D scale+det=%.2e, GUI checkcode OK', rel_scale_3d);
end
