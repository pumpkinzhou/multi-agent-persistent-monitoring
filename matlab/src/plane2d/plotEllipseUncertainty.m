function plotEllipseUncertainty(P, out)
%PLOTELLIPSEUNCERTAINTY  R_i(t) of every target; out from runEllipseEuler(..., struct('trace', true)).
plot(out.t, out.R, 'LineWidth', 1.2);
xlim([0 P.T]);  xlabel('time t');  ylabel('uncertainty R_i');
legend(arrayfun(@(target) sprintf('target %d', target), 1:P.numTargets, 'UniformOutput', false), 'Location', 'northeast', 'FontSize', 7);
end
