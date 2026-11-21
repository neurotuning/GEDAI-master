function S_val = GEDAI_sc_to_strength(sc)
% GEDAI_SC_TO_STRENGTH Map continuous Z3 scale factor sc to perceptual strength S_val.
log_sc_knots = [-1.0, -log10(3), -log10(2), 0.0, 1.0];
S_knots      = [10.0,       8.0,       7.0, 6.0, 0.1];
S_val = interp1(log_sc_knots, S_knots, log10(max(double(sc), 1e-12)), 'linear', 'extrap');
end
