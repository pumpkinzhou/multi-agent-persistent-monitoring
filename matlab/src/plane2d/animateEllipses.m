function animateEllipses(P, theta, out, frameEvery, videoFile)
%ANIMATEELLIPSES  Agents moving on their ellipses; the target marker grows with R_i, and R_i(t)
%   with a time cursor.  out comes from runEllipseEuler(P, theta, struct('trace', true, 'gradient', false)).
%   Defaults: frameEvery 4.  Give videoFile (e.g. 'run.mp4') to also record it (MATLAB only).
if nargin < 4, frameEvery = 4; end
if nargin < 5, videoFile = ''; end
if ~isempty(videoFile)
    if ~exist('VideoWriter', 'file')
        error('animateEllipses:noVideoWriter', 'recording needs VideoWriter (MATLAB); not available here');
    end
    vw = VideoWriter(videoFile, 'MPEG-4');  vw.FrameRate = 25;  open(vw);
end
maxR = max(out.R(:)) * 1.05;
agentColors = lines(P.numAgents + 3);
figure;
for k = 1:frameEvery:numel(out.t)
    clf
    subplot(1, 2, 1); hold on
    plotEllipses(P, theta, '');
    scatter(P.x(:, 1), P.x(:, 2), 40 + 500 * out.R(k, :)' / maxR, [0.2 0.45 0.8], 'filled');
    for agent = 1:P.numAgents
        plot(out.s(k, agent, 1), out.s(k, agent, 2), 'o', 'MarkerSize', 9, 'MarkerFaceColor', agentColors(agent + 3, :), 'MarkerEdgeColor', 'k');
    end
    title(sprintf('t = %.1f   sum R = %.1f', out.t(k), sum(out.R(k, :))));
    hold off
    subplot(1, 2, 2); hold on
    plot(out.t, out.R, 'LineWidth', 1.0);
    plot(out.t(k) * [1 1], [0 maxR], 'k-');
    xlim([0 P.T]);  ylim([0 maxR]);  xlabel('time t');  ylabel('uncertainty R_i');
    hold off
    drawnow
    if ~isempty(videoFile), writeVideo(vw, getframe(gcf)); end
end
if ~isempty(videoFile), close(vw); fprintf('animation saved to %s\n', videoFile); end
end
