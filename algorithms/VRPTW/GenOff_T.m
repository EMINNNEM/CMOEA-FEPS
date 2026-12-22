function Offspring = GenOff_T(Problem,UP,DP,MP)
% GenOff_T - Tournament-selected VRPTW offspring generator for FEPS.
%   Preserves FEPS's exact three mating pools (EP, DP, [EP, MP, DP]) and
%   exact n + d + N offspring budget, replacing uniform random pairing
%   (randperm) with binary TournamentSelection(2, ..., CalFitness) so that
%   parent selection pressure matches CCMO_VRP, APSEA_VRP, and BiCo_VRP,
%   using the identical shared vrptw_op variation + local search operator.

    Offspring1 = [];
    if ~isempty(UP)
        n1   = length(UP);
        Fit1 = CalFitness(UP.objs);
        M1   = TournamentSelection(2,2*n1,Fit1);
        Offspring1 = vrptw_op(Problem,UP(M1(1:n1)),UP(M1(n1+1:2*n1)));
    end

    Offspring2 = [];
    if ~isempty(DP)
        n2   = length(DP);
        Fit2 = CalFitness(DP.objs,DP.cons);
        M2   = TournamentSelection(2,2*n2,Fit2);
        Offspring2 = vrptw_op(Problem,DP(M2(1:n2)),DP(M2(n2+1:2*n2)));
    end

    Pop3 = [UP, MP, DP];
    n3   = length(MP);
    Fit3 = CalFitness(Pop3.objs,Pop3.cons);
    M3   = TournamentSelection(2,2*n3,Fit3);
    Offspring3 = vrptw_op(Problem,Pop3(M3(1:n3)),Pop3(M3(n3+1:2*n3)));

    Offspring = [Offspring1, Offspring2, Offspring3];
end
