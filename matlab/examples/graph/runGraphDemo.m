%RUNGRAPHDEMO  IFAC 2017 examples: 4 line segments in a grid, 8 targets, T = 100.
%
%   example = 1: 4 agents, one per line.   example = 2: 6 agents, all 10 allocations.
%   The paper reports J* = 32.59 (example 1) and J* = 15.69 for the best allocation of
%   example 2 (extra agents on lines 1 and 3), 21.02 for the worst (three agents on
%   line 1).  Step sizes and iteration counts are not given in the paper, so the numbers
%   printed here are this implementation's, not a reproduction.
%
%   Run `setup` once first.  Optional variables before running: example (1), numIter
%   (300), headless (false, skips the figures), animate (true, 3-D animation of the best
%   allocation after the plots), videoFile ('', or e.g. 'graph.mp4' to record it; MATLAB only).

if ~exist('example', 'var'),  example  = 1;     end
if ~exist('numIter', 'var'),  numIter  = 300;   end
if ~exist('headless', 'var'), headless = false; end
if ~exist('animate', 'var'),  animate  = true;  end
if ~exist('videoFile', 'var'), videoFile = '';  end

addpath(fileparts(fileparts(fileparts(mfilename('fullpath')))));   % matlab/, for setup.m
setup;
P = paperGraphProblem(100);
if example == 1, numAgents = 4; else, numAgents = 6; end
results = allocateAgents(P, numAgents, struct('iter', numIter, 'verbose', 1));

fprintf('\nranked allocations (agents on lines 1..4):\n');
for a = 1:numel(results)
    fprintf('  [%s]  J = %.3f  (initial sweeps: %.3f)\n', num2str(results(a).counts), ...
            results(a).J, results(a).Jinit);
end
best = results(1);
fprintf('best allocation [%s] with J = %.3f\n', num2str(best.counts), best.J);

if ~headless
    figure;
    subplot(2, 2, 1); hold on
    for l = 1:P.numLines
        a = P.origin(l, :);  b = a + P.len(l) * P.direction(l, :);
        plot([a(1) b(1)], [a(2) b(2)], 'k-', 'LineWidth', 2);
    end
    plot(P.X(:, 1), P.X(:, 2), 'ro', 'LineWidth', 2);
    text(P.X(:, 1) + 0.3, P.X(:, 2) + 0.3, num2str((1:P.numTargets)'), 'Color', 'r');
    axis equal; title('mission space'); hold off
    subplot(2, 2, 2); plot(best.history, 'LineWidth', 2);
    xlabel('iteration'); ylabel('J'); title(sprintf('cost, best allocation [%s]', num2str(best.counts)));
    figure;                                   % one subplot per line, one colour per agent
    cols = lines(7);
    for l = 1:P.numLines
        subplot(2, 2, l); hold on
        for i = find(P.segmentDistance(l, :) < P.r)
            plot([0 P.T], P.closest(l, i) * [1 1], '--', 'Color', [0.7 0.7 0.7]);
            text(P.T, P.closest(l, i), sprintf(' %d', i), 'Color', 'r');
        end
        for j = find(best.lineOf == l)
            sw = switchTimes(best.theta(j, :), best.W(j, :), best.s0(j));
            t = [0, sw];  s = [best.s0(j), repelem(best.theta(j, :), 2)];
            keep = t <= P.T;
            plot([t(keep), P.T], [s(keep), s(find(keep, 1, 'last'))], 'LineWidth', 1.2, 'Color', cols(mod(j - 1, 7) + 1, :));
        end
        xlabel('t'); ylabel('s (arc length)'); title(sprintf('line %d', l)); xlim([0 P.T]); hold off
    end
    if animate, animateGraph(P, best, 0.01, 20, videoFile); end
end
