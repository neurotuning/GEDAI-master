function [m_eff, c1, PR, burst_ratio] = GEDAI_compute_z3_noise_multiplier(Eval_sub, Evec_sub, refCOV_reg, evecs_Template_cov, SSI_top_PCs, minThreshold, epoch_samples)
% GEDAI_COMPUTE_Z3_NOISE_MULTIPLIER Compute closed-form Z3 noise multiplier law.
% Single shared implementation used across GEDAI, GEDAI_per_band, and
% GEDAI_bayesopt_strength to avoid formula drift.

[N_chans, ~, w_len] = size(Eval_sub);
M = max(1, SSI_top_PCs);
M_d = double(M);
c1_default = max(0.15, (M_d - 1.0) / max(M_d, 1.0));
if N_chans <= 2 || w_len < 1
    m_eff = M_d;
    c1 = c1_default;
    PR = M_d;
    burst_ratio = 1.0;
    return;
end
if nargin < 6 || isempty(minThreshold)
    minThreshold = 0;
end
if nargin < 7 || isempty(epoch_samples)
    epoch_samples = (M^3) * N_chans;
end

tiny = realmin('double');
all_evals_mat  = zeros(N_chans, w_len);
part_ratios    = zeros(1, w_len);
top1_cos       = zeros(1, w_len);
Template_guess = double(evecs_Template_cov);
refCOV_reg_d   = double(refCOV_reg);

for epo = 1:w_len
    ev_raw = abs(double(diag(Eval_sub(:, :, epo))));
    [ev, ord] = sort(ev_raw, 'ascend');
    all_evals_mat(:, epo) = ev;
    ev_act = ev(2:end);
    part_ratios(epo) = (sum(ev_act)^2) / max(sum(ev_act.^2), tiny);

    v_top1 = double(Evec_sub(:, ord(end), epo));
    p_top1 = refCOV_reg_d * v_top1;
    top1_cos(epo) = norm(Template_guess' * (p_top1 / max(norm(p_top1), tiny)));
end

peak_ev = all_evals_mat(end, :);
burst_ratio = prctile(peak_ev, 90) / max(median(peak_ev), tiny);
topq_mask = (peak_ev >= median(peak_ev));
if ~any(topq_mask)
    topq_mask = true(1, w_len);
end

m_min     = M_d / max(M_d - 1.0, 1.0);
r_sub     = (M_d^3) / max(double(N_chans - 1), 1.0);
w_ch_dof  = 1.0 ./ (1.0 + exp(-(r_sub - 0.85) / 0.08));
w_ep_dof  = 1.0 ./ (1.0 + exp((epoch_samples / max(double(N_chans), 1.0) - (M_d + 1.25)) / 0.25));
w_dof     = w_ch_dof * w_ep_dof;
n_dof     = max(1, round(w_ch_dof * min(round(M_d)^3, floor(epoch_samples / (M_d + 1.0))) + (1.0 - w_ch_dof) * (round(M_d)^3)));
k_start   = max(2, N_chans - n_dof + 1);
active_evals = all_evals_mat(k_start:end, topq_mask);
ev_floor  = 1e-6 * median(peak_ev(topq_mask));
pos_evals = log(active_evals(active_evals > ev_floor));
if numel(pos_evals) >= 2
    iqr_log = max(0.5, prctile(pos_evals, 75) - prctile(pos_evals, 25));
else
    iqr_log = 1.0;
end

PR = mean(part_ratios(topq_mask));
c1 = max(0.15, min(0.95, mean(top1_cos(topq_mask))));

if minThreshold == -4
    scale_factor = double(N_chans) / (M_d^2);
    excess_iqr = max(1.0, iqr_log / max(M_d - 1.0, 1.0));
    m_raw = (scale_factor * PR) / ((iqr_log^2) * c1 * (excess_iqr^2));
    m_floor = max(m_min, (M_d - 1.0) / (excess_iqr^3));
    m_eff = max(m_floor, min(1.5 * M_d, m_raw));
else
    c1_floor = (M_d - 1.0) / max(M_d, 1.0);
    w_nondip = min(1.0, max(0.0, (c1_floor - c1) / max(1.0 - c1_floor, 1e-12)) * ((min(1.0, M_d / max(PR, 1e-12))) ^ w_dof));
    iqr_ref = M_d - w_nondip;
    excess_iqr = 1.0 + max(0.0, iqr_log - iqr_ref) / max(M_d - 1.0, 1.0);
    iso_boost = 1.0 + w_dof * max(0.0, (PR / M_d)^2 - 1.0);
    m_raw = (M_d * PR * iso_boost) / ((iqr_log^2) * max(c1, c1_floor) * (excess_iqr^2));
    m_floor = max(m_min, (M_d - w_dof * (M_d - m_min) * w_nondip) / (excess_iqr^3));
    m_ceil = (1.5 * M_d) * ((M_d / 1.5) ^ w_dof);
    m_eff = max(m_floor, min(m_ceil, m_raw));
end
end
