#include <iostream>
#include <vector>
#include <optional>
#include <random>

enum {
    DOUBT = 0,
    ACCEPT = 1,
    NUM_ACTIONS
};

class Node {
    std::vector<double> regretSum;
    std::vector<double> strategy;
    std::vector<double> strategySum;
    double u;
    double pPlayer;
    double pOpponent;
    friend class LiarDieTrainer;
public:
    Node(int numActions) : regretSum(numActions, 0.0), strategy(numActions, 0.0), strategySum(numActions, 0.0), u(0.0), pPlayer(0.0), pOpponent(0.0) {}
    const std::vector<double>& getStrategy() {
        double normalizingSum = 0.0;
        for (int a = 0; a < strategy.size(); a++) {
            strategy[a] = regretSum[a] > 0 ? regretSum[a] : 0;
            normalizingSum += strategy[a];
        }
        for (int a = 0; a < strategy.size(); a++) {
            if (normalizingSum > 0) {
                strategy[a] /= normalizingSum;
            } else {
                strategy[a] = 1.0 / strategy.size();
            }
            strategySum[a] += pPlayer * strategy[a];
        }
        return strategy;
    }

    std::vector<double> getAverageStrategy() {
        double normalizingSum = 0.0;
        for (int a = 0; a < strategy.size(); a++) {
            normalizingSum += strategySum[a];
        }
        for (int a = 0; a < strategy.size(); a++) {
            if (normalizingSum > 0) {
                strategySum[a] = strategySum[a] / normalizingSum;
            } else {
                strategySum[a] = 1.0 / strategy.size();
            }
        }
        return strategySum;
    }
};

class LiarDieTrainer {
    int sides;
    std::vector<std::vector<std::optional<Node>>> responseNodes; // index by previousClaim and currentClaim
    std::vector<std::vector<std::optional<Node>>> claimNodes; // index by previousClaim and currentRoll
public:
    LiarDieTrainer(int sides) : sides(sides),
        responseNodes(sides, std::vector<std::optional<Node>>(sides + 1)),
        claimNodes(sides, std::vector<std::optional<Node>>(sides + 1))   {
        for (int myClaim = 0; myClaim < sides; myClaim++) {
            for (int oppClaim = myClaim+1; oppClaim <= sides; oppClaim++) {
                responseNodes[myClaim][oppClaim] = Node(oppClaim == sides ? 1 : 2); // Only ACCEPT if opponent claims the maximum, otherwise DOUBT or ACCEPT
            }
        }
        for (int oppClaim = 0; oppClaim < sides; oppClaim++) {
            for (int roll = 1; roll <= sides; roll++) {
                claimNodes[oppClaim][roll] = Node(sides - oppClaim); // Can claim any number between oppClaim+1 and sides
            }
        }
    }
    void train(int iterations) {
        std::vector<int> rollAfterAcceptingClaim(sides, 0);
        std::vector<double> regret(sides, 0.0); // array to store util for each action at a node
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_int_distribution<int> dist(0, sides-1);
        for (int iter = 0; iter < iterations; iter++) {
            // Initialize rolls and starting probabilities
            for (int i = 0; i < rollAfterAcceptingClaim.size(); i++) {
                rollAfterAcceptingClaim[i] = dist(gen) + 1; // Simulate a die roll
            }
            claimNodes[0][rollAfterAcceptingClaim[0]]->pPlayer = 1.0;
            claimNodes[0][rollAfterAcceptingClaim[0]]->pOpponent = 1.0;
            // Accumulate realization weights forward
            for (int oppClaim = 0; oppClaim <= sides; oppClaim++) {
                if (oppClaim > 0) {
                    for (int myClaim = 0; myClaim < oppClaim; myClaim++) {
                        Node &responseNode = responseNodes[myClaim][oppClaim].value();
                        const std::vector<double> &actionProb = responseNode.getStrategy();
                        if (oppClaim < sides) {
                            auto &claimNode = claimNodes[oppClaim][rollAfterAcceptingClaim[oppClaim]].value();
                            claimNode.pPlayer += responseNode.pPlayer * actionProb[ACCEPT];
                            claimNode.pOpponent += responseNode.pOpponent;
                        }
                    }
                }
                if (oppClaim < sides) {
                    for (int myRoll = 1; myRoll <= sides; myRoll++) {
                        Node &claimNode = claimNodes[oppClaim][myRoll].value();
                        const std::vector<double> &actionProb = claimNode.getStrategy();
                        for (int myClaim = oppClaim + 1; myClaim <= sides; myClaim++) {
                            if (actionProb[myClaim - oppClaim - 1] > 0) {
                                Node &nextNode = responseNodes[oppClaim][myClaim].value();
                                nextNode.pOpponent += actionProb[myClaim - oppClaim - 1] * claimNode.pPlayer;
                                nextNode.pPlayer += claimNode.pOpponent;
                            }
                        }
                    }
                }
            }
            
            // Back propagate utilities, adjusting regrets and strategies
            for (int oppClaim = sides; oppClaim >= 0; oppClaim--) {
                if (oppClaim < sides) {
                    // claim nodes
                    Node &claimNode = claimNodes[oppClaim][rollAfterAcceptingClaim[oppClaim]].value();
                    const std::vector<double> &actionProb = claimNode.getStrategy();
                    claimNode.u = 0.0;
                    for (int myClaim = oppClaim + 1; myClaim <= sides; myClaim++) {
                        Node &nextNode = responseNodes[oppClaim][myClaim].value();
                        claimNode.u += actionProb[myClaim - oppClaim - 1] * nextNode.u;
                        regret[myClaim - oppClaim - 1] = nextNode.u;
                    }
                    // Accumulate regrets
                    for (int a = 0; a < actionProb.size(); a++) {
                        claimNode.regretSum[a] += (regret[a] - claimNode.u) * claimNode.pOpponent;
                    }
                    claimNode.pOpponent = 0.0;
                    claimNode.pPlayer = 0.0;
                }
                if (oppClaim > 0) {
                    for (int myClaim = 0; myClaim < oppClaim; myClaim++) {
                        Node &responseNode = responseNodes[myClaim][oppClaim].value();
                        const std::vector<double> &actionProb = responseNode.getStrategy();
                        responseNode.u = 0.0;
                        double doubtUtil = rollAfterAcceptingClaim[myClaim] >= oppClaim ? -1.0 : 1.0;
                        responseNode.u += actionProb[DOUBT] * doubtUtil;
                        regret[DOUBT] = doubtUtil;
                        if (oppClaim < sides) {
                            // get the utility from the next claim node after accepting the claim
                            auto &nextNode = claimNodes[oppClaim][rollAfterAcceptingClaim[oppClaim]].value();
                            responseNode.u += actionProb[ACCEPT] * nextNode.u;
                            regret[ACCEPT] = nextNode.u;
                        }
                        // Accumulate regrets
                        for (int a = 0;  a < actionProb.size(); a++) {
                            responseNode.regretSum[a] += (regret[a] - responseNode.u) * responseNode.pOpponent;
                        }
                        responseNode.pOpponent = 0.0;
                        responseNode.pPlayer = 0.0;
                    }
                }
            }
            if (iter == iterations / 2) {
                for (auto nodes : responseNodes) {
                    for (auto node : nodes) {
                        if (node.has_value()) {
                            for (int a = 0; a < node->strategySum.size(); a++) {
                                node->strategySum[a] = 0;
                            }
                        }
                    }
                }
                for (auto nodes : claimNodes) {
                    for (auto node : nodes) {
                        if (node.has_value()) {
                            for (int a = 0;  a < node->strategySum.size(); a++) {
                                node->strategySum[a] = 0;
                            }
                        }
                    }
                }
            }
        }
    }
};

int main() {
    std::cout << "" << std::endl;
    return 0;
}