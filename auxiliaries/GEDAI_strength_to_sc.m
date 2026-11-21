function sc = GEDAI_strength_to_sc(S_val)
% GEDAI_STRENGTH_TO_SC Map perceptual denoising strength S_val to Z3 scale factor sc.
if isnan(S_val)
    sc = 0.5;
    return;
end
log_sc_knots = [-1.0, -log10(3), -log10(2), 0.0, 1.0];
S_knots      = [10.0,       8.0,       7.0, 6.0, 0.1];
sc = 10.0 .^ interp1(S_knots, log_sc_knots, double(S_val), 'linear', 'extrap');
end
