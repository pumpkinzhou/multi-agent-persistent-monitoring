function plotCostHistory(costHistory)
%PLOTCOSTHISTORY  Cost J vs. gradient-descent iteration.
plot(costHistory, 'LineWidth', 2);
xlabel('Number of Iterations');
ylabel('Cost J');
title('Cost vs. Number of Iterations');
end
