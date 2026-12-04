codes = [0.7, 0.1, 0.4, 0.9, 0.2];  % one solution, five codes
batch = ypea.Partition("g", n=4, k=2).decode(codes);
groups = batch{1};  % the groups of the first (and only) solution
disp(groups{1})
disp(groups{2})

masks = ypea.BinaryPartition("g", n=4, k=2).decode(codes);
disp(squeeze(masks))  % k by n: one row per group
