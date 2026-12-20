function plotUncertainty(P, out)
%PLOTUNCERTAINTY  R_i(t) of every node, with one strip per agent below the axis.
%   A coloured bar in an agent's strip is a trip (departure to arrival) and carries the number
%   of its destination node; gaps are the times the agent dwells at a node.  out comes from
%   runThreshold(P, theta, struct('trace', true)).
hold on
top = max(out.R(:)) * 1.05;  h = 0.07 * top;
cols = lines(max(P.numNodes, P.numAgents + 5));
for i = 1:P.numNodes
    plot(out.t, out.R(:, i), 'LineWidth', 1.3, 'Color', cols(i, :));
end
legend(arrayfun(@(i) sprintf('node %d', i), 1:P.numNodes, 'UniformOutput', false), 'Location', 'northeast');
ticks = [];  names = {};
for a = 1:P.numAgents
    lo = -h * (a + 0.3);  c = cols(a + 5, :);
    tr = out.trips(out.trips(:, 1) == a, :);
    tr(:, 5) = min(tr(:, 5), P.T);  % Clip only the displayed trip bars.
    for k = 1:size(tr, 1)
        fill([tr(k, 4) tr(k, 5) tr(k, 5) tr(k, 4)], [lo lo lo + h lo + h], c, 'FaceAlpha', 0.7, 'EdgeColor', 'none', ...
             'HandleVisibility', 'off');
        if tr(k, 5) - tr(k, 4) > 0.012 * P.T
            text((tr(k, 4) + tr(k, 5)) / 2, lo + h / 2, num2str(tr(k, 3)), 'HorizontalAlignment', 'center', 'FontSize', 6);
        end
    end
    ticks(end+1) = lo + h / 2;  names{end+1} = sprintf('agent %d trips', a);
end
xlim([0 P.T]);  ylim([-h * (P.numAgents + 0.5), top]);
yt = get(gca, 'YTick');  yt = yt(yt >= 0);
set(gca, 'YTick', [fliplr(ticks), yt], 'YTickLabel', [fliplr(names), arrayfun(@(v) sprintf('%g', v), yt, 'UniformOutput', false)]);
xlabel('time t');  ylabel('uncertainty R_i');
title('node uncertainty; bars below: trips (number = destination node)');
hold off
end
